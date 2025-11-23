#%%
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import torch.optim as optim
import pandas as pd
#%%
apartments_df = pd.read_csv("streeteasy.csv")

numerical_features = ['bedrooms', 'bathrooms', 'size_sqft', 'min_to_subway', 'floor', 'building_age_yrs',
                      'no_fee', 'has_roofdeck', 'has_washer_dryer', 'has_doorman', 'has_elevator', 'has_dishwasher',
                      'has_patio', 'has_gym']

# create tensor of input features
X = torch.tensor(apartments_df[numerical_features].values, dtype=torch.float)
# create tensor of targets
y = torch.tensor(apartments_df['rent'].values, dtype=torch.float).view(-1,1)

# %%
from sklearn.model_selection import train_test_split
X_train,X_test , y_train ,y_test = train_test_split(X,y,train_size = 0.7,random_state = 2)

# %%
# set a random seed - do not modify
torch.manual_seed(42)
#%%
model = nn.Sequential(
    nn.linear(14,128),
    nn.ReLU(),
    nn.Linear(128,64),
    nn.Relu(),
    nn.Linear(64,1)
)
loss = nn.MSELoss()
optimizer = optim.Adam(model.parameters(),lr = 0.001)
num_epochs = 1000
for i in range(num_epochs):
    predictions = model(X_train)
    MSE = loss(predictions,y_train)
    MSE.backward()
    optimizer.step()
    optimizer.zero_grad()
    if (i+1) % 100 == 0:
        print(f'Epoch [{i + 1}/{num_epochs}], MSE Loss: {MSE.item()}')


# %%
torch.save(model , 'model.pth')
# %%
## YOUR SOLUTIONS HERE ##
loaded_model = torch.load('model20k.pth')

predictions = loaded_model(X_test)

test_MSE = loss(predictions,y_test)

# show output
print('Test MSE is ' + str(test_MSE.item()))
print('Test Root MSE is ' + str(test_MSE.item()**(1/2)))
# %%import matplotlib.pyplot as plt
%matplotlib inline

plt.figure(figsize=(10, 6))
plt.scatter(y_test, predictions, label='Predictions', alpha=0.5, color='blue')

plt.xlabel('Actual Values (y_test)')
plt.ylabel('Predicted Values')

plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], linestyle='--', color='gray', linewidth=2,
         label="Actual Rent")
plt.legend()
plt.title('StreetEasy Dataset - Predictions vs Actual Values')
plt.show()

# %%
