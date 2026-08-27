"""
CIFAR100 dataset
CNN
"""
#import libraries
import torch
import torch.nn as nn
import torch.optim as optim #optimizasyon algosu
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np 


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


#load dataset
def get_data_loaders(batch_size = 64):
    transform = transforms.Compose([
        transforms.ToTensor(), #goruntuyu tensore cevir
        transforms.Normalize(((0.5, 0.5, 0.5)), (0.5, 0.5, 0.5))#rgb kanallarını normalize et
                             ])
    #train ve test dataset oluşturma 
    train_set = torchvision.datasets.CIFAR100(root = "./data", train = True, download= True, transform=transform )
    test_set = torchvision.datasets.CIFAR100(root = "./data", train = False, download= True, transform=transform )
    
    #data loader
    train_loader = torch.utils.data.DataLoader(train_set, batch_size = batch_size , shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size = batch_size , shuffle=False)
    return train_loader,test_loader
    
#visualize dataset
def imshow(img):
    #verileri normalize etmeden önceki haline çevir
    img = img / 2 + 0.5 #normalize işleminin tersi
    np_img = img.numpy() #tensor den numpy array a çevirir
    plt.imshow(np.transpose(np_img, (1,2,0))) #3 kanal için renkleri doğru şekilde gösterir
    plt.show()

def get_sample_images(train_loader): #veri kümesinden ornek gorselleri almak için fonksiyon
    data_iter = iter(train_loader)
    images,labels = next(data_iter)
    return images ,labels  

def visualize(n):
    train_loader, test_loader = get_data_loaders()
    

    #3 tane veri görselleştirme
    images, labels = get_sample_images(train_loader)
    plt.figure()
    for i in range(n):
        plt.subplot(1, n, i+1)
        plt.imshow(images[i].permute(1,2,0)) #gorsellestir.permute(1, 2, 0) derken şunu söylüyorsunuz: "Yeni tensörümde, sırasıyla eski 1. indeksi, sonra eski 2. indeksi, sonra eski 0. indeksi istiyorum."
        plt.title(f"Label: {labels[i].item()}")
        plt.axis("off")
    plt.show()
visualize(3)  
    
#build CNN model
class CNN(nn.Module):
    
    def __init__(self):
        super(CNN, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 32,kernel_size=3,padding=1)
        self.relu = nn.ReLU() #aktivasyon fonksiyonu
        self.pool = nn.MaxPool2d(kernel_size= 2,stride=2) #2x2 boyutunda pooling katmani
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) #64 filtreli ikinci convolution layer
        self.dropout = nn.Dropout(0.2) #dropout %20 oranında çalışır
        self.fc1 = nn.Linear(64*8*8,128) #fully connected layer 4096 = input , output = 128 
        self.fc2 = nn.Linear(128,100) #output layer
        #image 3x32x32 -> conv (32) -> relu(32) ->pool(16)
        # conv (16) -> relu (16) -> pool(8) -> image = 8x8
        
    
    def forward(self,x):
        """"
        image 3x32x32 -> conv(32) -> relu(32) -> pool(16)
        conv(16) -> relu(16) -> pool(8) -> image= 8x8
        flatten
        fc1 -> relu -> dropout 
        fc2 -> out
        
        """
        x = self.pool(self.relu(self.conv1(x))) #layer 1
        x = self.pool(self.relu(self.conv2(x))) #layer 2
        x = x.view(-1,64*8*8) #flatten
        x = self.dropout(self.relu(self.fc1(x)))#fully connected layer
        x = self.fc2(x)#output
        return x
model = CNN().to(device)    
    
#define loss func and optimizer
define_loss_and_optimizer = lambda model: (
    nn.CrossEntropyLoss(), #multi class classifacition problem
    optim.Adam(model.parameters(),lr=0.001,momentum = 0.9) #	momentum:algoritma lokal min e takılmayacak global min e odaklanacak .stochastic gradient descent
    )

#training
def train_model(model,train_loader,criterion,optimizer,epochs =5):
    model.train()
    train_losses = []
    for epoch in range(epochs):#dış döngü elimizdeki veriyi modelin kaç kere baştan öğreneceğini tutar
        total_loss = 0
        for images, labels in train_loader:
            images, labels = images.to(device) ,labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs,labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader) #ortalama kayıp hesaplama
        train_losses.append(avg_loss)
        print(f"Epoch: {epoch+1} / {epochs}, Loss: {avg_loss: .5f}")
            
    #kayip (loss) grafiği
    plt.figure()
    plt.plot(range(1,epochs+1),train_losses,marker = "o",linestyle = "-",label = "Train Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training Loss ")
    plt.legend()
    plt.show()
    
train_loader , test_loader = get_data_loaders()
model = CNN().to(device)
criterion,optimizer = define_loss_and_optimizer(model)
train_model(model, train_loader, criterion, optimizer,epochs = 100)


#test
def test_model(model,test_loader):
    model.eval() #degerlendirme modu
    correct = 0  #dogru tahmin sayacı
    total = 0 #toplam veri sayacı 
     
    with torch.no_grad(): #gradyan hesaplamasını kapat
         for images, labels in test_loader: #test veri setini kullanarak değerlendirme
             images, labels = images.to(device),labels.to(device) #verileri cihaza taşı
             
             outputs = model(images) #prediction
             _,predicted = torch.max(outputs,1) #en yuksek olasılıklı sınıfı seç
             total += labels.size(0) #toplam veri sayısı
             correct += (predicted == labels).sum().item() #doğru tahminleri say
    print(f"Test accuracy : {100 * correct/ total}%")
test_model(model, test_loader)
             
        

