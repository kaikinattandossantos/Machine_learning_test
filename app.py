import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm

X = np.array([
    [1, 2], [2, 3], [3, 3], 
    [6, 6], [7, 7], [8, 6]   
])
y = [0, 0, 0, 1, 1, 1]

# criando o modelo SVM com kernel linear
clf = svm.SVC(kernel='linear', C=1)
clf.fit(X, y)

# obtendo os coeficientes da reta de separação
w = clf.coef_[0]      # vetor de pesos (inclinação)
b = clf.intercept_[0] # bias (posição)
print(f"Equação do hiperplano: {w[0]:.2f}x + {w[1]:.2f}y + ({b:.2f}) = 0")

#  Plotando os dados, a linha e as margens
plt.figure(figsize=(7,5))

# pontos
plt.scatter(X[:,0], X[:,1], c=y, cmap=plt.cm.coolwarm, s=60)

# vetores de suporte
plt.scatter(clf.support_vectors_[:,0], clf.support_vectors_[:,1], 
            s=150, facecolors='none', edgecolors='k', label='Vetores de Suporte')

# Criando grid para desenhar as linhas
ax = plt.gca()
xlim = ax.get_xlim()
ylim = ax.get_ylim()
xx = np.linspace(xlim[0], xlim[1])
yy = -(w[0]/w[1]) * xx - b/w[1]   # linha de separação

margin = 1 / np.sqrt(np.sum(w ** 2))
yy_down = yy - np.sqrt(1 + (w[0]/w[1])**2) * margin
yy_up = yy + np.sqrt(1 + (w[0]/w[1])**2) * margin


plt.plot(xx, yy, 'k-', label='Hiperplano (linha de separação)')
plt.plot(xx, yy_down, 'k--', label='Margem inferior')
plt.plot(xx, yy_up, 'k--', label='Margem superior')

plt.legend()
plt.title("SVM - Margem Máxima e Vetores de Suporte")
plt.show()
