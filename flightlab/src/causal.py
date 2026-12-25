"""只用当前及更早的观测，立即输出，后续任何帧都不修改已发送的数据。"""
from temporal import *
class Forward:
    def __init__(self,X,T,P,gate):
        self.limit=motion_support()
        self.last=[None]*4
        self.X,self.T,self.P,self.gate=X,T,P,gate
        self.groups=0
        self.added=0
        self.conflicts=0
        self.updated=0
    def feed(self,frame,points,initial,A,S):
        if frame!=FIRST+self.groups:raise ValueError('帧序错误')
        obs=initial.copy()
        changed=0
        for c,p in enumerate(points):
            uv=p[:,1:3]
            state=np.full(len(uv),-1,int)
            if self.last[c] is not None:
                old,labels=self.last[c]
                # 相邻范围内只有唯一双向对应时才延续身份，不允许跨空帧。
                use=np.linalg.norm(old[:,None]-uv,axis=2)<=self.limit
                a,b=np.where(use&(use.sum(1,keepdims=True)==1)&(use.sum(0,keepdims=True)==1))
                state[b]=labels[a]
            a,b=np.where((initial[c,:,None]==uv[None]).all(-1))
            if np.unique(a).size!=len(a) or np.unique(b).size!=len(b):
                raise ValueError('重复观测')
            if len(a)!=np.isfinite(initial[c,:,0]).sum():raise ValueError('初始点来源不明')
            conflict=(state[b]!=-1)&(state[b]!=a)
            self.conflicts+=int(conflict.sum())
            state[b]=np.where(conflict,-2,a)
            self.last[c]=uv.copy(),state
            ids=state[state>=0]
            for m in np.flatnonzero((np.bincount(ids,minlength=4)==1)&~np.isfinite(initial[c,:,0])):
                obs[c,m]=uv[state==m][0]
                changed+=1
        self.groups+=1
        if changed:
            self.added+=changed;self.updated+=1
            answer=solve_observations(self.X,obs,self.T,self.P,A,self.gate)
            if answer is None:
                A=np.full((3,4),np.nan)
                S=np.full(6,np.nan)
            else:A,S=answer
        return obs,A,S
