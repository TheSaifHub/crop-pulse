# Images for the live upload part of the demo

Genuine, unedited dataset photos from the validator's **test** split. They were chosen because they show one typical outcome each, so they illustrate behaviour and are not evidence of accuracy. Measured rates are in [docs/input-validation.md](../docs/input-validation.md).

| File | What it is | Outcome | Source and licence |
|---|---|---|---|
| `1-banana-leaf.jpeg` | Diseased banana leaf (Pestalotiopsis) | Unsupported crop | [BananaLSD](https://data.mendeley.com/datasets/9tb7k297ff), CC BY 4.0 |
| `2-tomato-field-photo.jpg` | Tomato, late blight, photographed in the field | Unable to verify | [Tomato Leaf Disease Dataset, Pakistan](https://data.mendeley.com/datasets/3mbnb82mxd), CC BY 4.0 |
| `3-not-a-leaf.jpg` | A lamp | Invalid image | [Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02), CC BY 4.0 |
| `4-known-limitation-septoria.jpg` | Tomato, Septoria leaf spot, **not one of the four classes** | Passes the checks and is called Leaf mold 0.778, *Needs review*: a known weakness | [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset), CC BY-SA 3.0 |

The held-out sample tray inside the app supplies the supported tomato leaves.
