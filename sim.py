
import numpy as np
from scipy.ndimage import gaussian_filter

# ---------------- arm / contact parameters ----------------
L1=L2=0.5; M1=M2=1.5; LC1=LC2=0.25; I1=I2=M1*L1**2/12; G=9.81
BJ=0.5            # joint viscous friction (Nm s/rad)
TAU_MAX=25.0      # actuator saturation (Nm)
T_ACT=0.01        # actuator time constant (s)
KC=np.array([800.,800.]); DC=np.array([60.,60.])   # Cartesian impedance
DT=1e-3; NSUB=20; DTC=DT*NSUB; T_STEPS=200
F_STAR=10.0; A_MAX=0.006
IMG=32; XR=(0.25,0.85); YR=(-0.45,-0.05)

def fk(q):
    q1,q2=q[:,0],q[:,1]
    x=L1*np.cos(q1)+L2*np.cos(q1+q2); y=L1*np.sin(q1)+L2*np.sin(q1+q2)
    return np.stack([x,y],1)
def jac(q):
    q1,q2=q[:,0],q[:,1]; s1,c1=np.sin(q1),np.cos(q1); s12,c12=np.sin(q1+q2),np.cos(q1+q2)
    J=np.zeros((len(q),2,2))
    J[:,0,0]=-L1*s1-L2*s12; J[:,0,1]=-L2*s12; J[:,1,0]=L1*c1+L2*c12; J[:,1,1]=L2*c12
    return J
def ik(p):
    x,y=p[:,0],p[:,1]; c2=(x**2+y**2-L1**2-L2**2)/(2*L1*L2); c2=np.clip(c2,-1,1)
    q2=-np.arccos(c2)  # elbow-up for points below base
    q1=np.arctan2(y,x)-np.arctan2(L2*np.sin(q2),L1+L2*np.cos(q2))
    return np.stack([q1,q2],1)
def gravity(q):
    q1,q2=q[:,0],q[:,1]
    g2=M2*LC2*G*np.cos(q1+q2); g1=(M1*LC1+M2*L1)*G*np.cos(q1)+g2
    return np.stack([g1,g2],1)
def mass_cor(q,qd):
    c2=np.cos(q[:,1]); s2=np.sin(q[:,1])
    m11=M1*LC1**2+I1+M2*(L1**2+LC2**2+2*L1*LC2*c2)+I2
    m12=M2*(LC2**2+L1*LC2*c2)+I2; m22=M2*LC2**2+I2
    h=M2*L1*LC2*s2
    cor=np.stack([-h*qd[:,1]*(2*qd[:,0]+qd[:,1]), h*qd[:,0]**2],1)
    return m11,m12,m22,cor

TYPES=['blur','noise','occlusion','lowlight','dropout']

class Batch:
    """Vectorised batch of episodes. task: 0 reach-press, 1 contact tracking, 2 uncertain-surface press"""
    def __init__(self, task, ctype, sev, seed):
        rng=np.random.default_rng(seed); self.rng=rng
        n=len(task); self.n=n; self.task=np.asarray(task); self.ctype=np.asarray(ctype); self.sev=np.asarray(sev)
        self.ys=np.full(n,-0.30); self.ks=np.full(n,5000.)
        m3=self.task==2
        self.ys[m3]=-0.30+rng.uniform(-0.03,0.03,m3.sum()); self.ks[m3]=rng.uniform(2000,10000,m3.sum())
        self.cs=2*0.3*np.sqrt(self.ks*1.0)
        self.v=np.zeros(n); m2=self.task==1
        self.v[m2]=rng.choice([-1,1],m2.sum())*rng.uniform(0.03,0.08,m2.sum())
        x0=rng.uniform(0.40,0.70,n)
        x0[m2]=np.where(self.v[m2]>0, rng.uniform(0.38,0.75-0.33*np.abs(self.v[m2])/0.08,m2.sum()),
                         rng.uniform(0.35+0.33*np.abs(self.v[m2])/0.08,0.72,m2.sum()))
        self.x0=x0
        ee0=np.stack([rng.uniform(0.30,0.75,n), self.ys+rng.uniform(0.08,0.14,n)],1)
        self.q=ik(ee0); self.qd=np.zeros((n,2)); self.tau=gravity(self.q).copy()
        self.ref=ee0.copy(); self.t=0
        self.Fn=np.zeros(n); self.Ft=np.zeros(n)
        self.tau_prev=self.tau.copy()
        # corruption episode parameters
        self.occ_pos=rng.uniform(0,IMG,n); self.occ_v=rng.choice([-1,1],n)*rng.uniform(0.3,0.8,n)
        self.texture=rng.normal(0,0.03,(n,IMG,IMG))
        self.img_prev=None
    def target(self, t=None):
        t=self.t if t is None else t
        return self.x0+self.v*t*DTC
    def ee(self): return fk(self.q)
    def eevel(self):
        J=jac(self.q); return np.einsum('nij,nj->ni',J,self.qd)
    def physics(self):
        tau_rates=[]
        for _ in range(NSUB):
            p=fk(self.q); J=jac(self.q); pd=np.einsum('nij,nj->ni',J,self.qd)
            Fc=KC*(self.ref-p)-DC*pd
            tau_cmd=np.einsum('nji,nj->ni',J,Fc)+gravity(self.q)
            tau_cmd=np.clip(tau_cmd,-TAU_MAX,TAU_MAX)
            self.tau+= (tau_cmd-self.tau)*DT/T_ACT
            pen=self.ys-p[:,1]
            Fn=np.where(pen>0, np.maximum(self.ks*pen-self.cs*pd[:,1],0.),0.)
            Ft=-0.2*Fn*np.tanh(pd[:,0]/0.01)
            Fext=np.stack([Ft,Fn],1)
            tau_tot=self.tau+np.einsum('nji,nj->ni',J,Fext)-gravity(self.q)-BJ*self.qd
            m11,m12,m22,cor=mass_cor(self.q,self.qd)
            r=tau_tot-cor; det=m11*m22-m12**2
            qdd=np.stack([(m22*r[:,0]-m12*r[:,1])/det,(-m12*r[:,0]+m11*r[:,1])/det],1)
            self.qd+=qdd*DT; self.q+=self.qd*DT
            self.Fn_true=Fn
        self.Fn=self.Fn_true
        self.Ft=Ft
    def sensors(self):
        p=self.ee(); pd=self.eevel()
        fn=self.Fn+self.rng.normal(0,0.2,self.n); ft=self.Ft+self.rng.normal(0,0.2,self.n)
        prop=np.concatenate([self.q,self.qd*0.2,(p-[0.55,-0.25])*5,pd,(self.ref-[0.55,-0.25])*5],1)
        return prop, np.stack([fn,ft],1)/10.0
    def render(self):
        n=self.n; tx=self.target(); p=self.ee()
        cols=np.arange(IMG)[None,None,:]; rows=np.arange(IMG)[None,:,None]
        def to_px(x,y):
            return (x-XR[0])/(XR[1]-XR[0])*(IMG-1), (YR[1]-y)/(YR[1]-YR[0])*(IMG-1)
        u_t,v_t=to_px(tx,self.ys+0.012); u_e,v_e=to_px(p[:,0],p[:,1]); _,v_s=to_px(tx,self.ys)
        img=0.12+self.texture.copy()
        img+=0.35*np.exp(-((rows-v_s[:,None,None])**2)/(2*0.6**2))*(rows>=v_s[:,None,None]-1.0)
        img+=0.45*np.exp(-((cols-u_e[:,None,None])**2+(rows-v_e[:,None,None])**2)/(2*1.0**2))
        img+=0.9*np.exp(-((cols-u_t[:,None,None])**2+(rows-v_t[:,None,None])**2)/(2*0.8**2))
        img=self.corrupt(np.clip(img,0,1))
        return np.clip(img,0,1).astype(np.float32)
    def corrupt(self,img):
        rng=self.rng
        for ci,name in enumerate(TYPES):
            for s in (1,2,3):
                m=(self.ctype==ci)&(self.sev==s)
                if not m.any(): continue
                x=img[m]
                if name=='blur':
                    sig=[1.0,2.0,3.5][s-1]; x=gaussian_filter(x,(0,sig,sig))
                elif name=='noise':
                    x=x+rng.normal(0,[0.10,0.25,0.50][s-1],x.shape)
                elif name=='occlusion':
                    w=[4,7,10][s-1]; c=self.occ_pos[m][:,None]
                    cols=np.arange(IMG)[None,:]
                    d=np.abs(((cols-c)+IMG/2)%IMG-IMG/2)
                    mask=(d<w/2)[:,None,:]
                    x=np.where(mask,0.05,x)
                elif name=='lowlight':
                    x=x*[0.5,0.25,0.1][s-1]+rng.normal(0,0.05,x.shape)
                elif name=='dropout':
                    drop=rng.random(m.sum())<[0.2,0.4,0.6][s-1]
                    x=np.where(drop[:,None,None],0.0,x)
                img[m]=x
        self.occ_pos=(self.occ_pos+self.occ_v)%IMG
        return img
    def expert(self):
        tx=self.target(); p=self.ee()
        dx=np.clip(tx+self.v*DTC-self.ref[:,0],-A_MAX,A_MAX)
        hover=np.clip((self.ys+0.06)-self.ref[:,1],-A_MAX,A_MAX)
        near=np.abs(p[:,0]-tx)<0.015
        contact=self.Fn>0.3
        dy=np.where(contact, np.clip(-0.0005*(F_STAR-self.Fn),-0.003,0.003),
                    np.where(near,-0.004,hover))
        return np.stack([dx,dy],1)
    def step(self,a):
        a=np.clip(a,-A_MAX,A_MAX)
        self.ref=self.ref+a
        self.tau_prev=self.tau.copy()
        self.physics(); self.t+=1
