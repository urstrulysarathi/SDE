from sde import Laboratory
lab = Laboratory(seed=42, budget=5)
c = lab.experiment(0)
p, m = lab.experiment(1), lab.experiment(-1)
a, b = (p+m)/2-c, (p-m)/2
print('Observations:', lab.history)
print(f'Discovered law: y = {a}x² + ({b})x + ({c})')
print('Verification RMSE:', lab.verify(lambda x:a*x*x+b*x+c))
print('Experiments remaining:', lab.remaining)
