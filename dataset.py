from pathlib import Path

from openpyxl import load_workbook
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


SPLIT_DIR = Path(__file__).resolve().parent / "data"
DATASET_DIR = SPLIT_DIR / "images"
CLASS_NAMES = (
    "butterfly", "cat", "chicken", "cow", "dog",
    "elephant", "horse", "sheep", "spider", "squirrel",
)
NUM_CLASSES = len(CLASS_NAMES)


class AnimalsDataset(Dataset):
    def __init__(self, dataset_dir, excel_path, transform=None):
        self.dataset_dir = Path(dataset_dir)
        self.transform = transform
        self.relative_paths = []
        self.labels = []

        # 使用课程提供的划分与类别编号。
        excel_path = Path(excel_path)
        workbook = load_workbook(excel_path, read_only=True, data_only=True)
        try:
            rows = workbook.active.values
            if next(rows) != ("relative_path", "class_name", "class_id", "split"):
                raise ValueError(f"划分表表头不匹配：{excel_path}")
            for row_number, (image_path, class_name, class_id, split) in enumerate(rows, 2):
                if (
                    not isinstance(class_id, int)
                    or not 0 <= class_id < NUM_CLASSES
                    or CLASS_NAMES[class_id] != class_name
                    or not isinstance(image_path, str)
                    or Path(image_path).parent.as_posix() != class_name
                    or split != excel_path.stem
                ):
                    raise ValueError(f"划分表第 {row_number} 行有误：{excel_path}")
                self.relative_paths.append(image_path)
                self.labels.append(class_id)
        finally:
            workbook.close()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image_path = self.dataset_dir / self.relative_paths[index]
        with Image.open(image_path) as original_image:
            image = original_image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index]


def get_transform(train=False):
    # 训练集用随机增强，验证集和测试集保持确定性。
    if train:
        image_transforms = [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
        ]
    else:
        image_transforms = [transforms.Resize(256), transforms.CenterCrop(224)]
    image_transforms += [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    return transforms.Compose(image_transforms)
