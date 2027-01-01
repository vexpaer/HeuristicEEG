import numpy as n
def features(x):
 x=x.astype(float)
 a=x[[0,1,2,3,8,12,13,14,15,16,17,18,19,20,7,5,6,4,9,25,24,27,26,29,28,23,22,21]].reshape(2,14,-1)
 epre=n.diff(a[:,:,0:400],axis=0)[0].reshape(14,-1,10).mean(-1)
 estart=n.diff(a[:,:,400:800],axis=0)[0].reshape(14,-1,10).mean(-1)
 return n.concatenate([((epre-epre.mean(1,keepdims=True))/(epre.std()+1e-15)).ravel(),((estart-estart.mean(1,keepdims=True))/(estart.std()+1e-15)).ravel()])
def score(x,w):return features(x)@w[:-1]+w[-1]
