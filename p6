import numpy as np
import matplotlib.pyplot as plt


def power(v):
    # Note: v * 8 * (1 - v / 40) reaches max power 80.0 W at v = 20.0 V (current = 4.0 A)
    return v * 8 * (1 - v / 40)


N, T = 9, 50
cells = np.random.uniform(0, 40, N)
fitness = power(cells)
best = cells[np.argmax(fitness)]
history = []

for _ in range(T):
    new = cells.copy()
    for i in range(N):
        neighbours = [(i - 1) % N, (i + 1) % N]
        j = max(neighbours, key=lambda k: fitness[k])
        new[i] = cells[i] + np.random.rand() * (cells[j] - cells[i])

    cells = np.clip(new, 0, 40)
    fitness = power(cells)

    if np.max(fitness) > power(best):
        best = cells[np.argmax(fitness)]

    history.append(power(best))

print("Best Voltage:", round(best, 2), "V")
print("Maximum Power:", round(power(best), 2), "W")
print("Current:", round(8 * (1 - best / 40), 2), "A")

# Optional plot of best power across iterations
plt.plot(range(1, T + 1), history)
plt.xlabel("Iterations")
plt.ylabel("Best Power (W)")
plt.title("Convergence Curve")
plt.show()

