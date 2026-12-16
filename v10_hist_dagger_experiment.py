import numpy as np, torch, torch.nn as nn, json
from itertools import product
from collections import defaultdict
import game as gm
from stable_baselines3 import DQN
from duel_env import encode_obs, FixedCyclePolicy, TwoColorBPriorityPolicy, make_opponent, RLModelPolicy
from exact_agent import ExactAgent
COLORS=gm.COLORS; cfg=gm.Config(); H=8; torch.manual_seed(0); np.random.seed(0)
IDX={c:i for i,c in enumerate(COLORS)}
def enc(my,op,rd,hm,ho):
    base=encode_obs(my,op,rd-1,60)
    h=np.zeros(3*H*2,dtype=np.float32)
    for i,c in enumerate(hm[-H:]): h[i*3+IDX[c]]=1
    for i,c in enumerate(ho[-H:]): h[H*3+i*3+IDX[c]]=1
    return np.concatenate([base,h])
class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.f=nn.Sequential(nn.Linear(97,1024),nn.ReLU(),nn.Linear(1024,1024),nn.ReLU(),nn.Linear(1024,3))
    def forward(self,x): return self.f(x)
# ---------- exact cycle data ----------
entries=[]  # dict obs, cycle, seat, rd, my, opp, act, hm, ho
def collect_exact(c,seat):
    a=b=gm.start(cfg); ag=ExactAgent(cfg,known_cycle=c,cap=36); L=len(c); hm=ho=''
    for rd in range(1,80):
        oppmove=c[(rd-1)%L]
        if seat=='A': my,op=a,b; act=ag.act(a,b,rd); ca,cb=act,oppmove
        else: my,op=b,a; act=ag.act(b,a,rd); ca,cb=oppmove,act
        entries.append({'obs':enc(my,op,rd,hm,ho),'c':c,'seat':seat,'rd':rd,'my':my,'opp':op,'act':act,'hm':hm,'ho':ho})
        a,b,_,_=gm.step(a,b,ca,cb,cfg); ag.observe(oppmove,rd)
        if seat=='A': hm+=ca; ho+=cb
        else: hm+=cb; ho+=ca
        if a.hp<=0 or b.hp<=0: break
cycles=[''.join(t) for L in range(1,6) for t in product('RGB',repeat=L)]
for c in cycles: collect_exact(c,'A'); collect_exact(c,'B')
print('exact entries',len(entries),flush=True)
# ---------- teacher v9e data vs non-cycles ----------
v9=DQN.load('rl_dqn_champion_v9e')
def v9act(my,op,rd):
    o=encode_obs(my,op,rd-1,60); a,_=v9.predict(o,deterministic=True); return COLORS[int(a)]
teachers=[('model:rl_dqn_champion_v8c',make_opponent('model:rl_dqn_champion_v8c',cfg)),
          ('model:rl_dqn_champion_v7',make_opponent('model:rl_dqn_champion_v7',cfg)),
          ('bg',TwoColorBPriorityPolicy('G')),('br',TwoColorBPriorityPolicy('R')),
          ('dualBG',make_opponent('dual:BG:d3',cfg))]
for name,opppol in teachers:
    for seat in ('A','B'):
        a=b=gm.start(cfg); hm=ho=''
        for rd in range(1,80):
            if seat=='A':
                my,op=a,b; ca=v9act(a,b,rd); cb=opppol.act(a,b,rd)
            else:
                my,op=b,a; ca=opppol.act(a,b,rd); cb=v9act(b,a,rd)
            entries.append({'obs':enc(my,op,rd,hm,ho),'c':name,'seat':seat,'rd':rd,'my':my,'opp':op,'act':ca if seat=='A' else cb,'hm':hm,'ho':ho})
            a,b,_,_=gm.step(a,b,ca,cb,cfg)
            if seat=='A': hm+=ca; ho+=cb
            else: hm+=cb; ho+=ca
            if a.hp<=0 or b.hp<=0: break
print('with teacher',len(entries),flush=True)
# 精确循环/DAgger 标签优先：删除与循环标签冲突的教师样本
cycset=set(cycles)
exact_obs={}
for e in entries:
    if e['c'] in cycset: exact_obs.setdefault(e['obs'].tobytes(),e['act'])
entries=[e for e in entries if e['c'] in cycset or exact_obs.get(e['obs'].tobytes(),e['act'])==e['act']]
print('after teacher conflict filter',len(entries),flush=True)
# ---------- conflict relabel on same 97-obs ----------
def outcome_margin(e,first):
    c=e['c']; rd=e['rd']; a=e['my']; b=e['opp']; L=len(c)
    rn=rd+1; o=c[(rn-1)%L]
    a,b,_,_=gm.step(a,b,first,o,cfg)
    ag=ExactAgent(cfg,known_cycle=c,cap=36)
    while a.hp>0 and b.hp>0 and rn<100:
        rn+=1; o=c[(rn-1)%L]; ca=ag.act(a,b,rn); a,b,_,_=gm.step(a,b,ca,o,cfg)
    if a.hp<=0 and b.hp<=0: return a.hp-b.hp
    if a.hp<=0: return -1000
    if b.hp<=0: return a.hp-b.hp
    return -1000
def relabel(entries):
    groups=defaultdict(list)
    for i,e in enumerate(entries):
        if e['c'] in cycles: groups[e['obs'].tobytes()].append(i)
    Y=[COLORS.index(e['act']) for e in entries]
    conf=un=0
    for key,idxs in groups.items():
        acts=set(Y[i] for i in idxs)
        if len(acts)<=1: continue
        conf+=1; chosen=None; best_score=-10**9
        for act in ('G','R','B'):
            ai=COLORS.index(act)
            margins=[outcome_margin(entries[i],act) for i in idxs]
            score=min(margins) if all(x>0 for x in margins) else -1000 + sum(margins)/len(margins)
            if score>best_score:
                best_score=score; chosen=ai
        if chosen is None:
            un+=1; chosen=COLORS.index('G')
        for i in idxs: Y[i]=chosen
    print('relabel conflicts',conf,'unresolved',un,flush=True)
    return Y
Y=relabel(entries)
X=torch.tensor(np.array([e['obs'] for e in entries]),dtype=torch.float32)
Y=torch.tensor(Y,dtype=torch.long)
net=Net()
def train(epochs,lr=5e-4):
    opt=torch.optim.Adam(net.parameters(),lr=lr); lossf=nn.CrossEntropyLoss()
    for ep in range(epochs):
        perm=torch.randperm(len(X))
        for i in range(0,len(X),512):
            idx=perm[i:i+512]; opt.zero_grad(); loss=lossf(net(X[idx]),Y[idx]); loss.backward(); opt.step()
    with torch.no_grad(): return (net(X).argmax(1)==Y).float().mean().item()
def act(my,op,rd,hm,ho):
    with torch.no_grad():
        z=net(torch.tensor(enc(my,op,rd,hm,ho)).unsqueeze(0)); return COLORS[int(z.argmax())]
def game(polA,polB):
    r,l=gm.play_game(polA,polB,cfg,cap=100,record=True); return r
def eval_all():
    zero=loss=0; rows=[]
    for c in cycles:
        # A
        a=b=gm.start(cfg); hm=ho=''
        for rd in range(1,100):
            o=c[(rd-1)%len(c)]; ca=act(a,b,rd,hm,ho); cb=o
            a,b,_,_=gm.step(a,b,ca,cb,cfg); hm+=ca; ho+=cb
            if a.hp<=0 or b.hp<=0: break
        wA = (a.hp>b.hp) if (a.hp<=0 and b.hp<=0) else (b.hp<=0)
        # B
        a=b=gm.start(cfg); hm=ho=''
        for rd in range(1,100):
            o=c[(rd-1)%len(c)]; ca=o; cb=act(b,a,rd,hm,ho)
            a,b,_,_=gm.step(a,b,ca,cb,cfg); hm+=cb; ho+=ca
            if a.hp<=0 or b.hp<=0: break
        wB = (b.hp>a.hp) if (a.hp<=0 and b.hp<=0) else (a.hp<=0)
        loss += (not wA)+(not wB); zero += (not wA and not wB)
        rows.append((c,wA,wB))
    return zero,loss,rows
print('train acc',train(300),flush=True)
torch.save(net.state_dict(),'/tmp/hist_net_0.pt')
z,l,rows=eval_all(); print('iter0 zero',z,'seat losses',l,flush=True)
json.dump({'zero':z,'loss':l,'rows':rows},open('/tmp/hist_iter0.json','w'),indent=1)
# DAgger iterations
hard=set()
for it in range(1,5):
    new=[]
    for c in cycles:
        for seat in ('A','B'):
            a=b=gm.start(cfg); ag=ExactAgent(cfg,known_cycle=c,cap=36); hm=ho=''; L=len(c)
            for rd in range(1,100):
                om=c[(rd-1)%L]
                if seat=='A': my,op=a,b; ta=ag.act(a,b,rd); sa=act(a,b,rd,hm,ho); ca,cb=sa,om
                else: my,op=b,a; ta=ag.act(b,a,rd); sa=act(b,a,rd,hm,ho); ca,cb=om,sa
                new.append({'obs':enc(my,op,rd,hm,ho),'c':c,'seat':seat,'rd':rd,'my':my,'opp':op,'act':ta,'hm':hm,'ho':ho})
                a,b,_,_=gm.step(a,b,ca,cb,cfg); ag.observe(om,rd)
                if seat=='A': hm+=ca; ho+=cb
                else: hm+=cb; ho+=ca
                if a.hp<=0 or b.hp<=0: break
    # combine old exact/teacher + new; relabel
    # oversample DAgger states of currently failing cycles
    extra=[]
    for e in new:
        if e['c'] in hard: extra += [e]*3
    allentries=entries+new+extra
    Y2=relabel(allentries)
    X=torch.tensor(np.array([e['obs'] for e in allentries]),dtype=torch.float32); Y=torch.tensor(Y2,dtype=torch.long)
    print('iter',it,'data',len(X),'acc',train(120),flush=True)
    z,l,rows=eval_all(); torch.save(net.state_dict(),f'/tmp/hist_net_{it}.pt')
    print('iter',it,'zero',z,'seat losses',l,flush=True)
    json.dump({'zero':z,'loss':l,'rows':rows},open(f'/tmp/hist_iter{it}.json','w'),indent=1)
    hard={r[0] for r in rows if not (r[1] and r[2])}
    if l==0: break
