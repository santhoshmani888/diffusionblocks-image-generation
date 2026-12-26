
from torch.utils.data import DataLoader
from torchvision import datasets, transforms



def get_cifar10_loader(
    root="./data",
    batch_size=8,
    train=True,
    generator=None,
    drop_last=False,
):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
    ])

    dataset = datasets.CIFAR10(
        root=root,
        train=train,
        download=True,
        transform=transform,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=0,
        pin_memory=False,
        generator=generator,
        drop_last=drop_last,
    )
