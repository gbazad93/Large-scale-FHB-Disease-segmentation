from os.path import splitext, join, isfile
from os import listdir
import numpy as np
from glob import glob
import torch
from torch.utils.data import Dataset
import logging
import cv2


def read_image_chw(path, size):
    """Load one field image the same way ``BasicDataset`` loads images.

    Returns a float32 CHW array scaled to 0..255 in RGB order.
    """
    rgb = _read_rgb(path)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    chw = BasicDataset.preprocess(rgb, scale=1)
    return np.ascontiguousarray(chw * 255.0, dtype=np.float32)


def _read_rgb(path):
    """Read an image as RGB uint8.

    ``cv2.imread`` returns BGR. The previous call passed ``cv2.COLOR_BGR2RGB``
    as the imread flag, which does not convert channels (that constant equals
    ``IMREAD_ANYCOLOR``). ResNet-18 ImageNet weights expect RGB, so the
    conversion happens here.
    """
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class BasicDataset(Dataset):
    """Pairs each image id with one mask file.

    Sample files in this repo use ids such as ``CP1_4626`` and masks named
    ``CP1_4626_mask.png``. Pass ``mask_suffix='_mask'`` for those pairs.

    The five shipped masks contain only the colors (0, 0, 0), (21, 21, 21),
    and (25, 25, 25). This loader remaps 21 to green and 25 to red, then
    thresholds to a 3-channel 0/1 target. It does not assign disease names
    to those colors. ``size`` is the square side both tensors are resized to.
    The historical default is 1024. ``scale`` is kept for existing callers
    and is not the resize.
    """

    def __init__(self, imgs_dir, masks_dir, scale=1, mask_suffix='', size=1024):
        self.imgs_dir = imgs_dir
        self.masks_dir = masks_dir
        self.scale = scale
        self.mask_suffix = mask_suffix
        self.size = int(size)
        if self.size <= 0:
            raise ValueError('size must be positive')

        assert 0 < scale <= 1, 'Scale must be between 0 and 1'

        self.ids = sorted(
            splitext(file)[0]
            for file in listdir(imgs_dir)
            if not file.startswith('.') and isfile(join(imgs_dir, file))
        )
        logging.info(f'Creating dataset with {len(self.ids)} examples')

    def __len__(self):
        return len(self.ids)

    @classmethod
    def preprocess(cls, pil_img, scale):

        img_nd = pil_img

        if len(img_nd.shape) == 2:
            img_nd = np.expand_dims(img_nd, axis=2)

        if img_nd.max() > 1:
            img_nd = img_nd / 255

        img_nd = np.array(img_nd)
        img_nd = np.einsum('ijk->kij', img_nd)
        return img_nd

    def mask_to_class(self, mask):
        mask2 = np.zeros((3, mask.shape[1],mask.shape[2]))
        mask2[0, :,:] = np.where(mask[:,:,1]+mask[:,:,2]>0, 0, 1)
        mask2[1, :,:] = mask[:,:,1]
        mask2[2, :,:] = mask[:,:,2]


        mask2 = mask2*255
        return mask2


    def _load_mask(self, path):
        """Remap the annotation colors, then nearest-resize to ``size``.

        Nearest-neighbor runs after the color remap so gray levels 21 and 25
        are not blended into values the exact color test would drop.
        """
        mask = _read_rgb(path)
        mask[np.all(mask == (21, 21, 21), axis=-1)] = (0, 255, 0)
        mask[np.all(mask == (25, 25, 25), axis=-1)] = (255, 0, 0)
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        mask2 = np.einsum('ijk->kij', mask)
        mask2 = mask2 / 255.0
        mask2 = np.where(mask2 > 0.99, 1.0, 0.0)
        return np.ascontiguousarray(mask2, dtype=np.float32)

    def __getitem__(self, i):
        idx = self.ids[i]
        mask_file = glob(join(self.masks_dir, idx + self.mask_suffix + '.*'))
        img_file = glob(join(self.imgs_dir, idx + '.*'))

        assert len(mask_file) == 1, \
            f'Either no mask or multiple masks found for the ID {idx}: {mask_file}'
        assert len(img_file) == 1, \
            f'Either no image or multiple images found for the ID {idx}: {img_file}'

        mask2 = self._load_mask(mask_file[0])
        img = read_image_chw(img_file[0], self.size)

        assert img.size == mask2.size, \
            f'Image and mask {idx} should be the same size, but are {img.size} and {mask2.size}'

        return {
           'image': torch.from_numpy(img).type(torch.FloatTensor),
            'mask': torch.from_numpy(mask2).type(torch.FloatTensor)
        }
