import numpy as n
def features(x):
 x=x.astype(float)
 a=x[[0,1,2,3,8,12,13,14,15,16,17,18,19,20,7,5,6,4,9,25,24,27,26,29,28,23,22,21]].reshape(2,14,-1)
 estart=n.diff(a[:,:,400:800],axis=0)[0].reshape(14,-1,10).mean(-1)
 m=x[[12,13,14,15,25,24,27,26]].reshape(2,4,-1)
 g=m.mean(1,keepdims=True)
 fg=n.fft.rfft(g.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 dg=abs(fg)**2+1e-30
 vg=n.stack([n.log(dg[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 hg=vg[0]-vg[1]
 l=m-m.mean(1,keepdims=True)
 fl=n.fft.rfft(l.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 dl=abs(fl)**2+1e-30
 vl=n.stack([n.log(dl[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 hl=vl[0]-vl[1]
 return n.concatenate([((estart-estart.mean(1,keepdims=True))/(estart.std()+1e-15)).ravel(),(hg[:,2:12].reshape(hg.shape[0],5,2,4).mean(2)).ravel(),(hl[:,2:12].mean(1)).ravel()])
def score(x,w):return features(x)@w[:-1]+w[-1]
