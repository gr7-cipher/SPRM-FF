# Data

The raw recordings (about 5.2 GB) are not in this repository. They are available
from the corresponding author of the paper on request.

Put each recording in its own folder, with one single-channel TIFF file per
frame. Frames are ordered by the last number in the file name.

| Folder | Frames | Height x width | File names | Frames used for the reported counts |
|---|---|---|---|---|
| `40nm` | 1546 | 504 x 1120 | `dat00001.tiff` ... | first 500 |
| `80nm` | 1803 | 792 x 1088 | `dat00001.tiff` ... | first 500 |
| `100nm` | 291 | 411 x 1000 | `200nmPol (1).tif` ... | all |
| `200nm` | 306 | 552 x 1280 | `dat00001.tiff` ... | all |

Two things to know before comparing recordings:

- **Intensity scales differ.** The `100nm` recording uses a 16-bit range (values
  up to about 65,500). The others stay near a 12-bit range (up to about 4,100).
  Step heights in counts, and the 40-count detection limit, are therefore not
  comparable between `100nm` and the rest.
- **The `100nm` files are named `200nmPol`.** The folder name and the file names
  disagree about the sample. Check the acquisition record before using this
  recording for a statement about particle size.
