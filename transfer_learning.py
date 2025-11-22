import json
import os.path
from tqdm import tqdm
import torchvision.models
from PIL import Image
import torch


class DataSet_(torch.utils.data.Dataset):
    def __init__(self, path, train=True, transform=None):
        self.path = os.path.join(path, 'train' if train else 'test')
        self.transform = transform
        with open(os.path.join(self.path, 'format.json'), 'r') as file_:
            self.format = json.load(file_)

        self.length = 0
        self.files = []
        self.targets = torch.eye(10)

        for dir_, target_ in self.format.items():
            path = os.path.join(self.path, dir_)
            list_files = os.listdir(path)
            self.length += len(list_files)
            self.files.extend(map(lambda x_: (os.path.join(path, x_), target_), list_files))

    def __getitem__(self, item):
        path, target = self.files[item]
        img = Image.open(path)
        if self.transform:
            img = self.transform(img)
        t = self.targets[target]
        return img, t

    def __len__(self):
        return self.length


def train(model, train_loader, optim, criterion, num_epochs):
    model.train()
    for epoch_ in range(num_epochs):
        train_tqdm = tqdm(train_loader, leave=True)
        lm_count = 0
        loss_mean = 0
        for data, target in train_tqdm:
            output = model(data)
            loss = criterion(output, data)
            optim.zero_grad()
            loss.backward()
            optim.step()
            lm_count += 1
            loss_mean += 1 / lm_count * loss.item() + (1 - 1 / lm_count) * loss_mean
            train_tqdm.set_description(f'Epoch= {epoch_ + 1} / {num_epochs}, loss mean: {loss_mean:.4f} ')
    model_st = model.state_dict()
    torch.save(model_st, 'resnet50_trf_learning.pth')


def test(model, test_dataloader, criterion):
    model.eval()
    correct = 0
    loss = 0
    count = 0
    test_tqdm = tqdm(test_dataloader, leave=True)
    for data, target in test_tqdm:
        output = model(data)
        prediction = torch.argmax(output, dim=1)
        t_target = torch.argmax(target, dim=1)
        loss += criterion(output, target).item()
        correct += torch.sum(prediction == t_target).item()
        count += 1
    loss /= count
    correct /= len(test_dataloader)
    print(f"Correct: {correct}, loss: {loss}")


def main():
    resnet_weights = torchvision.models.ResNet50_Weights.DEFAULT
    transform = resnet_weights.transforms()

    model = torchvision.models.resnet50(weights=resnet_weights)
    model.requires_grad_(False)

    model.fc = torch.nn.Linear(512 * 4, 10)
    model.fc.requires_grad_(True)

    train_dataset = DataSet_('../datasets/dogs', train=True, transform=transform)
    train_dataloader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=32, shuffle=True)
    test_dataset = DataSet_('../datasets/dogs', train=False, transform=transform)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

    optim = torch.optim.Adam(params=model.fc.parameters(), lr=0.001, weight_decay=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    num_epochs = 15

    train(model, train_dataloader, optim, criterion, num_epochs)
    test(model, test_dataloader, criterion)







