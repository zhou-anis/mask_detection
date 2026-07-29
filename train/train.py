import torch.nn
import torchvision
from torch.utils.data import random_split, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.models import efficientnet_v2_s
from config import Configuration as cfg


writer = SummaryWriter(cfg.logs_path)

weights = cfg.weights
transform = weights.transforms()
all_dataset = torchvision.datasets.ImageFolder(
    cfg.data_dir,
    transform=transform,
)
model = efficientnet_v2_s(weights=weights)
model.classifier.add_module('output', torch.nn.Linear(in_features=model.classifier[1].out_features, out_features=2))
model.to(cfg.device)


train_size = int(len(all_dataset) * cfg.train_ratio)
val_size = len(all_dataset) - train_size
train_dataset, val_dataset = random_split(all_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(cfg.seed))

train_dt = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)
val_dt = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False)


count = 0
global_step = 0
best_acc = 0.0

print(all_dataset.class_to_idx)

optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='max',
    patience=cfg.scheduler_patience,
    factor=cfg.scheduler_factor,
)

for epoch in range(cfg.epochs):

    # training phase
    model.train()
    training_loss = 0
    total_train_steps = 0
    training_accuracy = 0
    for batch_idx, (images, labels) in enumerate(train_dt):
        global_step += 1
        images = images.to(cfg.device)
        labels = labels.to(cfg.device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        training_loss += loss.item()  # average loss of each batch
        training_accuracy += (torch.argmax(outputs, dim=1) == labels).sum().item()
        total_train_steps += labels.size(0)
        avg_loss = training_loss / (batch_idx + 1)

        if (batch_idx + 1) % 100 == 0:
            writer.add_scalar('Train/Loss', training_loss, global_step)
            print('Training Loss: {:.4f}'.format(avg_loss))


    train_accuracy = training_accuracy / total_train_steps
    epoch_loss = training_loss/len(train_dt)
    writer.add_scalar('Epoch_t/Accuracy', train_accuracy, epoch)
    writer.add_scalar('Epoch_t/Loss', epoch_loss, epoch)
    print('Epoch:{}----Training Accuracy: {:.4f}---Training Loss: {:.4f}'.format((epoch + 1), train_accuracy, epoch_loss))

    # evaluating phase
    model.eval()

    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for batch_idx, (images, labels) in enumerate(val_dt):
            images = images.to(cfg.device)
            labels = labels.to(cfg.device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            pred = outputs.argmax(dim=1)

            val_correct += (pred == labels).sum().item()
            val_total += labels.size(0)

            avg_val_loss = val_loss / (batch_idx+1)
            if (batch_idx+1) % 100 == 0:
                print('Evaluating Loss: {:.4f}'.format(avg_val_loss))


    val_acc = val_correct / val_total
    val_loss = val_loss / len(val_dt)
    writer.add_scalar('Epoch_e/Accuracy', val_acc, epoch)
    writer.add_scalar('Epoch_e/Loss', val_loss, epoch)
    print('Epoch:{}----Evaluating Accuracy: {:.4f}---Evaluating Loss: {:.4f}'.format((epoch + 1), val_acc, val_loss))



    if val_acc > best_acc:
        count = 0
        best_acc = val_acc
        torch.save(model, cfg.save_path)
        print('So Far Best Acc: {:.4f}----model save successfully'.format(best_acc))
    else:
        count += 1
        if count >= cfg.early_stop_patience:
            print('Early stopped  Best Acc: {:.4f}----model save successfully'.format(best_acc))

            break

    scheduler.step(val_acc)
