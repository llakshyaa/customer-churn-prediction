import pandas as pd 
import numpy as np

df = pd.read_csv('Churn_Modelling.csv')
# print(df.head())
print(df['Exited'].value_counts())

df.drop(columns=['RowNumber','CustomerId','Surname'],inplace=True)
# print(df.head())


df=pd.get_dummies(df,columns=['Geography','Gender'],drop_first=True)
print(df.head())

X=df.drop(columns=['Exited'])
y=df['Exited']
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=1)
# print(y)

from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()

X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)
# print(X_test_scaled)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

model = Sequential([
    Input(shape=(11,)),
    Dense(3, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.summary()

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history=model.fit(
    X_train_scaled,
    y_train,
    epochs=100,
    validation_split=0.2,
    batch_size=32,
    validation_data=(X_test_scaled, y_test)
)

model.layers[0].get_weights()
y_log=model.predict(X_test_scaled)
y_pred=np.where(y_log>0.5,1,0)

from sklearn.metrics import accuracy_score
print(accuracy_score(y_test,y_pred))

import matplotlib.pyplot as plt
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.show()

# save the trained model
model.save("churn_model.h5")

# save the scaler (VERY IMPORTANT)
import joblib
joblib.dump(scaler, "scaler.pkl")
