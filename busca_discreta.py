import numpy as np
import matplotlib.pyplot as plt
np.random.seed(87897)
def f(cidades, x):
    s = 0
    for i in range(len(x)):
        p1 = cidades[x[i]]
        p2 = cidades[x[(i+1)%len(x)]]
        s += np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
    return s

def atualiza_plot(cidades,x, t):
    if len(t)>0:
        for linha in t:
            linha.remove()
        t = []
    for i in range(len(x)):
        p1 = cidades[x[i]]
        p2 = cidades[x[(i+1)%len(x)]]
        if i == 0:
            l= ax.plot([p1[0],p2[0]],[p1[1],p2[1]],c='g')
        elif i == len(x)-1:
            l= ax.plot([p1[0],p2[0]],[p1[1],p2[1]],c='r')
        else:
            l= ax.plot([p1[0],p2[0]],[p1[1],p2[1]],c='k')
        t.append(l[0])
        ax.set_title(f_opt)
    return t
        
        
    
fig = plt.figure(1)
ax = fig.add_subplot(1,1,1)


N = 25
cidades = np.random.uniform(low = -6, high= 12, size=(N,2))
origem = [0, 1]
ax.scatter(cidades[:,0], cidades[:,1])
ax.scatter(origem[0], origem[1])

cidades = np.vstack((
    origem,cidades
))


x_opt = np.random.permutation(N)+1
x_opt = np.append(
    [0],x_opt
)
f_opt = f(cidades, x_opt)
t = atualiza_plot(cidades,x_opt, [])


#Busca aleatória global
hist = [f_opt]
max_it = 100000
for i in range(max_it):
    x_cand = np.random.permutation(N)+1
    x_cand = np.append(
        [0],x_cand
    )
    f_cand = f(cidades, x_cand)
    
    if f_cand < f_opt:
        f_opt = f_cand
        x_opt = x_cand
        t = atualiza_plot(cidades,x_opt,t)
        plt.pause(.1)
    hist.append(f_opt)

plt.figure(2)
plt.plot(hist)
plt.show()






bp = 1