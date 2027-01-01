import numpy as n
def features(x):
 x=x.astype(float)
 m=x[[12,13,14,15,25,24,27,26]].reshape(2,4,-1)
 b=m[:,[0,1,0,2]]-m[:,[2,3,1,3]]
 fb=n.fft.rfft(b.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 cb=fb[0]*fb[1].conj()/(1e-30+abs(fb[0])*abs(fb[1]))
 a=x[[0,1,2,3,8,12,13,14,15,16,17,18,19,20,7,5,6,4,9,25,24,27,26,29,28,23,22,21]].reshape(2,14,-1)
 estart=n.diff(a[:,:,400:800],axis=0)[0].reshape(14,-1,10).mean(-1)
 return n.concatenate([(cb[:,2:12,6:30].imag.mean(1)).ravel(),((estart-estart.mean(1,keepdims=True))/(estart.std()+1e-15)).ravel()])
def score(x,w):return features(x)@w[:-1]+w[-1]
