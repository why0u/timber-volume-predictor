import csv
from statistics import mean
import joblib

def feature(row, power):
    return row[0] ** power * row[1]

def fit(rows, power):
    x = [feature(row, power) for row in rows]
    y = [row[2] for row in rows]
    slope = sum((a-mean(x))*(b-mean(y)) for a,b in zip(x,y))/sum((a-mean(x))**2 for a in x)
    return power, slope, mean(y)-slope*mean(x)

def predict(model, row):
    power, slope, intercept = model
    return intercept+slope*feature(row,power)

if __name__ == '__main__':
    with open('trees.csv') as file:
        rows = [tuple(float(r[k]) for k in ('Girth','Height','Volume')) for r in csv.DictReader(file)]
    test = rows[2::5]
    train = [r for i,r in enumerate(rows) if i%5 != 2]
    for k in (1,3,5):
        errors = []
        for i,row in enumerate(train):
            neighbors = sorted(train[:i]+train[i+1:],key=lambda r: abs(feature(r,2)-feature(row,2)))
            errors.append(abs(mean(r[2] for r in neighbors[:k])-row[2]))
        print('KNN', k, 'CV MAE', mean(errors))
    scores = {}
    for power in (0,1,2):
        errors = [abs(predict(fit(train[:i]+train[i+1:],power),r)-r[2]) for i,r in enumerate(train)]
        scores[power] = mean(errors)
    model = fit(train,min(scores,key=scores.get))
    errors = [predict(model,r)-r[2] for r in test]
    print(scores, model, 'MAE',mean(map(abs,errors)), 'R2',1-sum(e*e for e in errors)/sum((r[2]-mean(t[2] for t in test))**2 for r in test))
    joblib.dump(model,'model.joblib')
