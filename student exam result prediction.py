
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
# load data
data=pd.read_csv("dataset.csv")
data.columns = data.columns.str.strip()

print(data.head())
print("Datset shape:",data.shape)


#data undersanding
X=data[['hours_studied','attendance']]


data['result']=data['result'].str.strip().map({'Fail':0,'Pass':1})
y=data['result']


# training testing split
X_train, X_test, y_train, y_test=train_test_split(X, y, test_size=0.3,random_state=42,stratify=y)
model=LogisticRegression()
model.fit(X_train, y_train)

# model evaluation
y_pred=model.predict(X_test)

accuracy=accuracy_score(y_test,y_pred)
print("Accuracy of model is ",accuracy)


print("Actual value:",list(y_test))
print("predicted value:", [int(i) for i in list(y_pred)])


# make prediction
new_student = pd.DataFrame({
    'hours_studied': [5],
    'attendance': [90]
})


result=model.predict(new_student)

if result[0]==1:
    print("PASS")
else:
    print("FAIL")