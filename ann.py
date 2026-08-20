"""
Digit classification with the MNIST dataset

"""
#library
import torch
import torch.nn as nn 
import torch.optim as optim
import torchvision 
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("used device:",device )

#data loading
def get_data_loaders(batch_size=64): #her iterasyonda islenecek veri miktarı, toplam veri miktarını 64 paket haline getiriyoruz 
    
    transform = transforms.Compose([
         transforms.ToTensor(),#goruntuyu tensore cevirir ve 0-255 -> 0-1 olceklendir
         transforms.Normalize((0.5), (0.5,)) #piksel değerlerini -1 ile 1 arasına olcekler
    ])
    
    train_set = torchvision.datasets.MNIST(root = "./data", train = True, download = True, transform = transform ) #train dataset loaded
    test_set = torchvision.datasets.MNIST(root = "./data", train = False, download = True, transform = transform ) #test dataset loaded
    
    train_loader = torch.utils.data.DataLoader(train_set,batch_size=batch_size,shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set,batch_size=batch_size,shuffle=True)
    
    return train_loader,test_loader

train_loader,test_loader = get_data_loaders()

#data visualization
def visualize_samples(loader,n): # n:loader icinden kac veri görmek istediğimizi söylüyor.
    images,labels= next(iter(loader)) #ilk batch den goruntu ve etiketleyici alalim.
    print(images[0].shape)
    fig, axes = plt.subplots(1, n, figsize=(10,5)) #n farklı goruntu icin gorsellestirme alani 
    for i in range(n):
        axes[i].imshow(images[i].squeeze(), cmap="gray")
        axes[i].set_title(f"label: {labels[i].item()}")
        axes[i].axis("off")#eksenleri gizle
    plt.show()
    
visualize_samples(train_loader, 4)

#define ann model
class NeuralNetwork(nn.Module): #pytorch un nn.module sınıfından miras alıyor
#Bir sınıf içinde tanımladığımız bir değişkeni, o sınıfın her metodundan erişilebilir yapmak istiyorsanız, onu self. ile bir nesne özelliği (instance attribute) haline getirmeniz gerekir. 
#sınıfınn içinde tanımladığımız methodlardan değişkenlere erişmek için sınıfı tanımlarken parametreler arasında self olmalıdır.     

   def __init__(self):  #neural network inşa etmek için geerkli olan bilesenleri tanimla
       super(NeuralNetwork, self).__init__() #üst sınıfa erişmek için kullanılır. burada ust __init__() fonksiyonuna eriştik.
       
       
       #elimizde bulunan goruntuleri vektor haline cevirelim (1D) 
       self.flatten = nn.Flatten() #çok boyutlu bir tensöru (örn 2D) tek boyutlu bir vektöre dönüştürür
       #burada import ettiğimiz torch.nn as ann kütüphanesinden Flatten class ından bir nesne (self.flatten) oluşturduk 
       #nn.Module sınıfının içinde önceden tanımlanmış bir __call__  fonksiyonu vardır bu fonksiyon sayesinde biz class ı parametre vererek çağırabiliyoruz.
       
       
       
       # ilk tam bagli katmani olustur
       self.fc1 =nn.Linear(28*28,128) 
       
       
       #aktivasyon fonksiyonunu oluştur
       self.relu = nn.ReLU() 
       
       
       #ikinci tam bağlı katman oluştur
       self.fc2 = nn.Linear(128,64)
       
       
       self.fc3 = nn.Linear(64,10) #çıktı katmanına output olarak 10 değerini vermek zorundayız çünkü biz 10 sınıflı (0-9) bir problem çözüyorum
       
       
       
   def forward(self,x):  #forward propagation : ileri yayılım  c: goruntu
       
     # x = 28*28 lik goruntu bunu 784 lük bir vector haline getirdik 
     x = self.flatten(x)
     x = self.fc1(x)  #birinci bagli katman
     x = self.relu(x) #aktivasyon fonksiyonu
     x = self.fc2(x)
     x = self.relu(x)
     x = self.fc3(x) #output katmanı
     
     return x #modelin çıktısını return ettik 
     




#kayip fonksiyonu (model gerçek değerden ne kdar uzak ) ve optimizasyon algoritması
define_loss_and_optimizer = lambda model: ( #bir model verildiğinde bu fonksiyon kayıp fonksiyon nesnesi ve optimizer nesnesi oluşturacak.
    nn.CrossEntropyLoss(),
    optim.Adam(model.parameters(), lr = 0.001)    
)





#train
def train_model(model,train_loader,criterion,optimizer,epochs = 10):
    
    model.train() #modelimizi eğitim moduna alalım. train() fonsiyonu nn.Module den miras alınan bir fonksiyondur.
    train_losses = [] #her bir epoch sonucunda elde edilen loss değerlerini saklamak icin liste
    
    for epoch in range(epochs): #belirtilen epoch saysı kadar train yapalım
        total_loss = 0 #toplam kayıp degeri
        
        for images, labels in train_loader : #tüm eğitim verileri üzerinden iterasyon gerçekleştir
            images , labels = images.to(device), labels.to(device) #verileri cihaza taşı 
            
            optimizer.zero_grad() #gradyanları sıfırla            
            predictions = model(images) #model nesnesini çağırdık. #modeli uygula, forward pro 
            loss = criterion(predictions,labels) #criterion, daha önce nn.CrossEntropyLoss() ile oluşturulmuş bir nesne. #loss heseplama
            loss.backward() #geri yayılımı gerçekleştirir. Gradyan hesabını sağlar.
            optimizer.step() #gradyanları kullanrak ağırlıkları günceller .update weights
            
            total_loss = total_loss + loss.item() #loss.item() → loss tensöründen sade bir sayı (float) çıkarır.
        
        avg_loss = total_loss /len(train_loader) #ortalama kayıp hesaplama
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss : .3f}")
        
   #loss graph
    plt.figure() #Matplotlib de boş bir çizim alanı oluşturmamızı söyler
    plt.plot(range(1, epochs+1), train_losses, marker = "o", linestyle = "-", label = "Train Loss")     
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend() #grafiğin üzerine açıklama kutusu ekler 
    plt.show()




#test
def test_model (model, test_loader):
    model.eval() #modeli değerlendirme moduna aldık
    correct = 0 #doğru tahmin sayacı
    total = 0 #toplam veri sayaci
    
    with torch.no_grad(): #gradayan hesaplama gereksiz olduğundan kapattık. bu blok içindeki işlemler için gradyan hesabı yapma talimatı verildi 
         for images ,labels in test_loader: #test veri kümesini döngüye al
             images ,labels = images.to(device), labels.to(device) #verileri cihaza taşı 
             predictions = model(images)
             _, predicted = torch.max(predictions, 1) #en yüksek olasılıklı sinifin etiketini bul 
             total += labels.size(0) #toplam veri sayısını güncelle
             correct += (predicted == labels).sum().item() #doğru tahminleri say
    print(f"Test Accuracy: {100*correct/total: .3f}%")         


#main
if __name__ ==  "__main__":
    train_loader, test_loader = get_data_loaders()
    visualize_samples(train_loader, 5)
    #create model and compile
    model = NeuralNetwork().to(device)
    criterion,optimizer = define_loss_and_optimizer(model)
    train_model(model, train_loader, criterion, optimizer)
    test_model(model, test_loader)
    



