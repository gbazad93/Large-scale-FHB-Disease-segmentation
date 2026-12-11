# Dataset card

This card describes the image and mask files that are in this repository. Measurements below were taken from those files (JPEG SOF0 and PNG IHDR headers, and pixels decoded with Pillow 13.0.0). Collection facts for the larger SDSU set are taken from `dataset/README.md` and were not re-measured, because those images are not in this tree.

## Files in this repository

`dataset/images` and `dataset/annotations` contain five pairs and no other files:

| Photograph | Annotation |
| --- | --- |
| `dataset/images/CP1_4626.JPG` | `dataset/annotations/CP1_4626_mask.png` |
| `dataset/images/CP1_4627.JPG` | `dataset/annotations/CP1_4627_mask.png` |
| `dataset/images/CP1_4628.JPG` | `dataset/annotations/CP1_4628_mask.png` |
| `dataset/images/CP1_4629.JPG` | `dataset/annotations/CP1_4629_mask.png` |
| `dataset/images/CP1_4630.JPG` | `dataset/annotations/CP1_4630_mask.png` |

The image id is the photograph filename without its extension (`CP1_4626`). The mask filename is that id plus `_mask.png`. `utils/dataset.py` pairs an id with one mask when `mask_suffix='_mask'`.

## Photograph format

Each of the five `.JPG` files has one baseline JPEG frame (SOF0):

- 8 bits per component, 3 components
- Stored size 3008 × 2008 (width × height)
- Exif Orientation is 1 (upper-left), so the stored size is the displayed size
- Decoded array shape `(2008, 3008, 3)`, dtype `uint8`

Each file also has an Exif APP1 segment and an MPF APP2 segment. A second JPEG start-of-image marker sits inside the Exif segment (an embedded thumbnail). Pillow 13.0.0 reports the container format as MPO and `n_frames` as 3. Seeking to frame 1 raises `ValueError: No data found for frame`. The picture that decodes is the single SOF0 frame above.

### Exif and XMP stored in the five JPEGs

The same values are stored on all five files:

| Field | Value |
| --- | --- |
| Exif Make | `NIKON CORPORATION` |
| Exif Model | `NIKON D750` |
| Exif Software | `Ver.1.10` |
| Exif Artist | `Babak Azad;Christopher Price` |
| Exif Copyright | `All Rights Reserved` |
| Exif DateTimeOriginal | `2022:07:26 10:55:38` |
| Exif pixel size | 3008 × 2008 |
| XMP CreatorTool | `NIKON D750 Ver.1.10` |
| XMP CreateDate | `2022-07-26T10:55:38.880` |
| XMP `dc:creator` | Babak Azad; Christopher Price |

Exif `DateTime` differs by file:

| File | Exif DateTime |
| --- | --- |
| `CP1_4626.JPG` | `2022:07:26 09:53:41` |
| `CP1_4627.JPG` | `2022:07:26 09:54:11` |
| `CP1_4628.JPG` | `2022:07:26 09:54:16` |
| `CP1_4629.JPG` | `2022:07:26 09:54:31` |
| `CP1_4630.JPG` | `2022:07:26 09:54:54` |

The XMP packet on each file has `dc:creator`, `xmp:CreateDate`, and `xmp:CreatorTool`. It has no `dc:rights` or `xmpRights` element. These tags are metadata inside the JPEG files.

`dataset/README.md` says the larger collection was photographed with a Canon Eos 5d mark iv (24-105mm lens) and a Nikon D750. The five files in this repository store Nikon D750 Make/Model tags.

## Annotation format

Each mask is an 8-bit RGB PNG (IHDR color type 2), non-interlaced, with no alpha channel. The stored size is 3008 × 2008, the same width and height as the paired photograph. Pillow reports mode `RGB` and shape `(2008, 3008, 3)`.

On every mask, red, green, and blue are equal at every pixel. The only RGB triples in the five files are `(0, 0, 0)`, `(21, 21, 21)`, and `(25, 25, 25)`. Each mask has 3008 × 2008 = 6,040,064 pixels. Counts of those triples:

| Mask | `(0, 0, 0)` | `(21, 21, 21)` | `(25, 25, 25)` |
| --- | ---: | ---: | ---: |
| `CP1_4626_mask.png` | 5,570,362 | 129,287 | 340,415 |
| `CP1_4627_mask.png` | 5,619,721 | 51,674 | 368,669 |
| `CP1_4628_mask.png` | 5,606,463 | 145,235 | 288,366 |
| `CP1_4629_mask.png` | 5,445,722 | 338,267 | 256,075 |
| `CP1_4630_mask.png` | 4,993,536 | 381,525 | 665,003 |

The three counts in each row sum to 6,040,064. The files on disk keep these gray values. They are not stored as red, green, or blue class colors.

## How `utils/dataset.py` reads these masks

`BasicDataset._load_mask` remaps those grays and then resizes. Gray 21 becomes green and gray 25 becomes red:

- `(21, 21, 21)` is replaced with `(0, 255, 0)`
- `(25, 25, 25)` is replaced with `(255, 0, 0)`
- `(0, 0, 0)` is left unchanged

The loader then divides by 255 and keeps a channel at 1 only where the value is greater than 0.99. After that step, channel 0 is 1 where the file had gray 25, channel 1 is 1 where the file had gray 21, and channel 2 is 0 for all three shipped colors. Gray 0 stays 0 on every channel.

The loader does not assign a disease name to gray 21 or gray 25. The top-level `README.md` states the same limit: the shipped annotations do not name a diseased color.

## The 12,000-image SDSU collection is not in this repository

`dataset/README.md` describes a collection that this git tree does not contain. As written in that file, the collection is 12,000 images of 3,000 x 4,000 pixels, gathered over 40 days in a field in the city of Volga belonging to SDSU, USA. It names Babak Azad and Christopher Price as the collectors, under the supervision of Dr. Naftchi, and a Canon Eos 5d mark iv with a 24-105mm lens and a Nikon D750 as the cameras. It says Babak Azad and Ahmed Abdallah annotated the images in the SDSU laboratory with the advice of a group of plant disease experts.

That paragraph follows `dataset/README.md`. This card does not add a count, a date range, a site, or a camera beyond that file and the five JPEGs measured above.

The five shipped photographs are 3008 × 2008. `dataset/README.md` states 3,000 x 4,000 for the 12,000-image collection. The 12,000 images are not here, so this card does not check that size against them.

The top-level `README.md` says this repository ships those five sample pairs, and that `dataset/README.md` names the 12,000-image collection.

## Requesting the full set

The 12,000 images are not published in this repository. No file in this repository states a contact address, request form, download URL, or data-use agreement for that collection. Someone who needs those images has to ask the repository owner. The concrete access details are left blank for the owner to fill in.

### TODO for the repository owner

- [ ] Who to contact, and the contact method to publish
- [ ] Request form or request URL, if there is one
- [ ] License for the photographs and the annotation masks
- [ ] Data-use agreement, if one is required

## License

The root `LICENSE` file is the MIT License, copyright (c) 2026 Bobby Azad. Its grant covers "this software and associated documentation files (the Software)". The license text does not say that the grant covers the photographs or the annotation masks.

Each of the five JPEGs stores an Exif Copyright tag whose text is `All Rights Reserved`. That string is metadata inside the image file. It is not a license document in the repository. Image licensing stays in the TODO above.
