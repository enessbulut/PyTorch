import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# veriyi oluşturma
def generate_data(seq_length =50,num_samples=1000):
    X =np.linspace(0, 100,num_samples) # 0 ile 100 arasında num_samples kadar veri oluştur
    Y = np.sin(X)
    sequence = [] # giriş dizilerini saklamak için 
    targets = [] # hedef değerleri saklamak için 
    
    for i in range(len(X)-seq_length):
        sequence.append(Y[i:i+seq_length]) # input
        targets.append(Y[i+seq_length]) #input dizisinden sonra gelen değer
    plt.figure(figsize=(8,4))
    plt.plot(X,Y,label='sin(t)',color='b',linewidth=2)
    plt.title("sinüs dalga grafiği")
    plt.xlabel("zaman(radyan)")
    plt.ylabel("genlik")
    plt.legend()
    plt.grid("True")
    plt.show()
   
    return np.array(sequence),np.array(targets)

sequence,targets = generate_data()
    



# rnn modelini olustur
class RNN(nn.Module):
    # Model oluşturulurken çalışır, katmanları hazırlar.
   # input_size  -> her adımda modele giren sayı adedi (bizde 1)
   # hidden_size -> RNN'in hafızasındaki sayı adedi
   # num_layers  -> üst üste kaç RNN katmanı olacağı
   # output_size -> modelin kaç sayı tahmin edeceği (bizde 1)
    def __init__(self,input_size,hidden_size,num_layers,output_size,batch_first="True"): #rnn layer
        super(RNN,self).__init__()
        self.rnn = nn.RNN(input_size,hidden_size,num_layers,batch_first=True) #rnn layer
        self.fc = nn.Linear(hidden_size, output_size)
   
    def forward(self,x):
        
        out,_=self.rnn(x) #rnn e girdiyi ver çıktıyı al
        out = self.fc(out[:,-1,:])
        return out
model = RNN(1,16,3,1)
   
    
   
    
#girdi → RNN 1 → RNN 2 → RNN 3  → Linear → tahmin

# rnn training
#hyperparameters
seg_length=50 #input dizisinin boyutu
input_size=1 #input dizisinin boyutu
hidden_size=16 #rnn in gizli katmanındaki dugum sayisi
output_size=1 #output boyutu ya da tahmin edilen deger
num_layers=1 #rnn katman sayısı 
epochs =20 
batch_size = 32
learning_rate = 0.001


#veriyi hazırlama  input_size 'ı doğru ayarlamak önmli!!!
X,y = generate_data(seg_length)
X = torch.tensor(X,dtype=torch.float32).unsqueeze(-1)
y=torch.tensor(y,dtype=torch.float32).unsqueeze(-1)

dataset=torch.utils.data.TensorDataset(X,y) #pytorch dataset oluşturma
dataLoader = torch.utils.data.DataLoader(dataset,batch_size=batch_size,shuffle=True)#numpy -> tensor ->  dataset -> dataloader

#model tanımlama
model = RNN(input_size,hidden_size,num_layers,output_size)
criterion=nn.MSELoss() #mean square error
optimazer = torch.optim.Adam(model.parameters(),lr=learning_rate)


for epoch in range(epochs):
    for batch_x,batch_y in dataLoader:
        optimazer.zero_grad() #gradyanları sıfırla
        pred_y = model(batch_x) #modelden tahmin al
        loss = criterion(pred_y,batch_y) #model tahmini ile gerçekte olanı karşılaştır ve loss hesapla
        loss.backward() #geri yayılım ile gradyanları hesapla
        optimazer.step() #ağırlıkları güncelle
    print(f"{epoch+1}/{epochs}, Loss:{loss.item():4f}")      

# rnn test and evulation 

#test için veri oluştur 
x_test = np.linspace(100, 110,seg_length).reshape(1, -1)
y_test =np.sin(x_test)

x_test2 = np.linspace(120, 130,seg_length).reshape(1, -1)
x_test2 = np.sin(x_test2)

x_test = torch.tensor(y_test,dtype= torch.float32).unsqueeze(-1)
x_test2 = torch.tensor(y_test,dtype= torch.float32).unsqueeze(-1)

model.eval()
prediction1 = model(x_test).detach().numpy()
prediction2 = model(x_test2).detach().numpy()


# sonuclari gorsellestir
plt.figure()
plt.plot(np.linspace(0, 100, len(y)), y, marker="o", label="Training dataset")
plt.plot(x_test.numpy().flatten(), marker="o", label="Test 1")
plt.plot(x_test2.numpy().flatten(), marker="o", label="Test 2")

plt.plot(
    np.arange(seg_length, seg_length + 1),
    prediction1.flatten(),
    "ro",
    label="Prediction 1",
)
plt.plot(
    np.arange(seg_length, seg_length + 1),
    prediction2.flatten(),
    "ro",
    label="Prediction 2",
)
plt.legend()
plt.show()

