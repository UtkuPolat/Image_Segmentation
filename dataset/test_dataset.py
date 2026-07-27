from pascal_voc import PascalVOCSegmentation

dataset = PascalVOCSegmentation(
    root="data/VOCdevkit/VOC2012",
    image_set="train",
)

print(len(dataset))

image, mask = dataset[0]

print(image.shape)
print(mask.shape)

print(mask.unique())