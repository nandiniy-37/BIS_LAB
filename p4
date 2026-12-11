import numpy as np

weights = np.array([2, 3, 4, 5])
profits = np.array([30, 30, 40, 50])
capacity = 10

n = 10
pa = 0.25
max_iter = 100
m = len(weights)


def fitness(x):
    w = np.sum(x * weights)
    p = np.sum(x * profits)
    return p if w <= capacity else 0


nests = np.random.randint(0, 2, (n, m))
scores = np.array([fitness(v) for v in nests])
best = nests[np.argmax(scores)].copy()

for _ in range(max_iter):
    for i in range(n):
        step = np.random.normal(0, 1, m)
        new = (nests[i] + (step > 0)).astype(int) % 2
        j = np.random.randint(n)
        if fitness(new) > scores[j]:
            nests[j] = new
            scores[j] = fitness(new)

    count = max(1, int(pa * n))
    worst = np.argsort(scores)[:count]
    for j in worst:
        nests[j] = np.random.randint(0, 2, m)
        scores[j] = fitness(nests[j])

    if np.max(scores) > fitness(best):
        best = nests[np.argmax(scores)].copy()

print("Best solution:", best)
print("Selected items:", np.where(best == 1)[0] + 1)
print("Total weight:", np.sum(best * weights))
print("Maximum profit:", fitness(best))

