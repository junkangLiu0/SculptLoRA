import os
import numpy as np
from torchvision import datasets, transforms
from utils.toolkit import split_images_labels
from PIL import Image
from shutil import move, rmtree
import torch

class iData(object):
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None

def build_transform(is_train, args):
    input_size = 224
    resize_im = input_size > 32
    if is_train:
        scale = (0.05, 1.0)
        ratio = (3. / 4., 4. / 3.)
        
        transform = [
            transforms.RandomResizedCrop(input_size, scale=scale, ratio=ratio),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]
        return transform

    t = []
    if resize_im:
        size = int((256 / 224) * input_size)
        t.append(
            transforms.Resize(size, interpolation=3),  # to maintain same ratio w.r.t. 224 images
        )
        t.append(transforms.CenterCrop(input_size))
    t.append(transforms.ToTensor())
    
    # return transforms.Compose(t)
    return t

class iCUB(iData):
    use_path = True
    train_trsf=build_transform(True, None)
    test_trsf=build_transform(False, None)
    common_trsf = [    ]

    class_order = np.arange(200).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(200).tolist()
        self.class_order = class_order

    def download_data(self):
        # assert 0, "You should specify the folder of your dataset"

        train_dset = datasets.ImageFolder(os.path.join(self.args['data_path'], 'train'))
        test_dset = datasets.ImageFolder(os.path.join(self.args['data_path'], 'val'))

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)

class iCIFAR10(iData):
    use_path = False
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
    ]

    test_trsf = [
        transforms.Resize(224),
        transforms.ToTensor()
        ]
    common_trsf = [
        transforms.Normalize(
            mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)
        ),
    ]

    class_order = np.arange(10).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(10).tolist()
        self.class_order = class_order

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR10(self.args['data_path'], train=True, download=True)
        test_dataset = datasets.cifar.CIFAR10(self.args['data_path'], train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )


class iCIFAR100(iData):
    use_path = False
    train_trsf=build_transform(True, None)
    test_trsf=build_transform(False, None)
    common_trsf = []
    class_order = np.arange(100).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(100).tolist()
        self.class_order = class_order

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR100(self.args['data_path'], train=True, download=True)
        test_dataset = datasets.cifar.CIFAR100(self.args['data_path'], train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )

class iIMAGENET_R(iData):
    use_path = True
    train_trsf=build_transform(True, None)
    test_trsf=build_transform(False, None)
    common_trsf = []

    class_order = np.arange(200).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(200).tolist()
        self.class_order = class_order

    def download_data(self):
        # load splits from config file
        if not os.path.exists(os.path.join(self.args['data_path'], 'train')) and not os.path.exists(os.path.join(self.args['data_path'], 'train')):
            self.dataset = datasets.ImageFolder(self.args['data_path'], transform=None)
            
            train_size = int(0.8 * len(self.dataset))
            val_size = len(self.dataset) - train_size
            
            train, val = torch.utils.data.random_split(self.dataset, [train_size, val_size])
            train_idx, val_idx = train.indices, val.indices
    
            self.train_file_list = [self.dataset.imgs[i][0] for i in train_idx]
            self.test_file_list = [self.dataset.imgs[i][0] for i in val_idx]

            self.split()

        train_data_config = datasets.ImageFolder(os.path.join(self.args['data_path'], 'train')).samples
        test_data_config = datasets.ImageFolder(os.path.join(self.args['data_path'], 'test')).samples
        self.train_data = np.array([config[0] for config in train_data_config])
        self.train_targets = np.array([config[1] for config in train_data_config])
        self.test_data = np.array([config[0] for config in test_data_config])
        self.test_targets = np.array([config[1] for config in test_data_config])


    def split(self):
        train_folder = os.path.join(self.args['data_path'], 'train')
        test_folder = os.path.join(self.args['data_path'], 'test')

        if os.path.exists(train_folder):
            rmtree(train_folder)
        if os.path.exists(test_folder):
            rmtree(test_folder)
        os.mkdir(train_folder)
        os.mkdir(test_folder)

        for c in self.dataset.classes:
            if not os.path.exists(os.path.join(train_folder, c)):
                os.mkdir(os.path.join(os.path.join(train_folder, c)))
            if not os.path.exists(os.path.join(test_folder, c)):
                os.mkdir(os.path.join(os.path.join(test_folder, c)))
        
        for path in self.train_file_list:
            if '\\' in path:
                path = path.replace('\\', '/')
            src = path
            dst = os.path.join(train_folder, '/'.join(path.split('/')[-2:]))
            move(src, dst)

        for path in self.test_file_list:
            if '\\' in path:
                path = path.replace('\\', '/')
            src = path
            dst = os.path.join(test_folder, '/'.join(path.split('/')[-2:]))
            move(src, dst)
        
        for c in self.dataset.classes:
            path = os.path.join(self.args['data_path'], c)
            rmtree(path)

class iIMAGENET_A(iData):
    use_path = True
    train_trsf=build_transform(True, None)
    test_trsf=build_transform(False, None)
    common_trsf = []

    class_order = np.arange(200).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(200).tolist()
        self.class_order = class_order

    def download_data(self):
        # assert 0, "You should specify the folder of your dataset"
        train_dir = os.path.join(self.args['data_path'], 'train')
        test_dir = os.path.join(self.args['data_path'], 'val')

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)

class iDOMAINNET(iData):
    """Non-destructive ImageFolder loader for the 10-session DomainNet split.

    The 10S benchmark uses the first ``num_classes`` sorted class folders and
    class-incremental sessions (20 classes per session in the supplied
    configs).  If train/test folders already exist they are read directly;
    otherwise an 80/20 per-class split is created in memory.
    """
    use_path = True
    train_trsf = build_transform(True, None)
    test_trsf = build_transform(False, None)
    common_trsf = []

    def __init__(self, args):
        self.args = args
        self.num_classes = int(args.get('domainnet_classes', 200))
        self.class_order = np.arange(self.num_classes).tolist()

    def download_data(self):
        root = self.args['data_path']
        if self.args.get('domainnet_domain'):
            from utils.domainnet_official import load_domain, common_top_classes
            class_ids = self.args.get('domainnet_class_ids')
            if class_ids is None:
                class_ids = common_top_classes(root, self.num_classes)
            if len(class_ids) != self.num_classes:
                raise ValueError('domainnet_class_ids length must equal domainnet_classes')
            train_samples, test_samples = load_domain(
                root, self.args['domainnet_domain'], class_ids)
            self.train_data, self.train_targets = split_images_labels(train_samples)
            self.test_data, self.test_targets = split_images_labels(test_samples)
            return
        train_root = os.path.join(root, 'train')
        test_root = os.path.join(root, 'test')
        val_root = os.path.join(root, 'val')
        if os.path.isdir(train_root) and os.path.isdir(test_root):
            train_dset = datasets.ImageFolder(train_root)
            test_dset = datasets.ImageFolder(test_root)
            train_samples = [(p, y) for p, y in train_dset.samples if y < self.num_classes]
            test_samples = [(p, y) for p, y in test_dset.samples if y < self.num_classes]
            self.train_data, self.train_targets = split_images_labels(train_samples)
            self.test_data, self.test_targets = split_images_labels(test_samples)
            return
        if os.path.isdir(train_root) and os.path.isdir(val_root):
            train_dset = datasets.ImageFolder(train_root)
            test_dset = datasets.ImageFolder(val_root)
            train_samples = [(p, y) for p, y in train_dset.samples if y < self.num_classes]
            test_samples = [(p, y) for p, y in test_dset.samples if y < self.num_classes]
            self.train_data, self.train_targets = split_images_labels(train_samples)
            self.test_data, self.test_targets = split_images_labels(test_samples)
            return
        if not os.path.isdir(root):
            raise FileNotFoundError(f'DomainNet root does not exist: {root}')
        dset = datasets.ImageFolder(root)
        classes = dset.classes[:self.num_classes]
        class_ids = set(range(len(classes)))
        seed = self.args.get('seed', 1993)
        if isinstance(seed, (list, tuple)):
            seed = seed[0]
        rng = np.random.RandomState(int(seed))
        train, test = [], []
        for class_id, class_name in enumerate(classes):
            paths = [p for p, y in dset.samples if y == class_id]
            if not paths:
                continue
            order = rng.permutation(len(paths))
            split = max(1, int(round(0.8 * len(paths))))
            train.extend((paths[i], class_id) for i in order[:split])
            test.extend((paths[i], class_id) for i in order[split:])
        if len(class_ids) != self.num_classes:
            raise ValueError(f'DomainNet expected {self.num_classes} classes, found {len(classes)}')
        self.train_data, self.train_targets = split_images_labels(train)
        self.test_data, self.test_targets = split_images_labels(test)


def jpg_image_to_array(image_path):
    """
    Loads JPEG image into 3D Numpy array of shape 
    (width, height, channels)
    """
    with Image.open(image_path) as image:      
        image = image.convert('RGB')
        im_arr = np.fromstring(image.tobytes(), dtype=np.uint8)
        im_arr = im_arr.reshape((image.size[1], image.size[0], 3))                                   
    return im_arr
