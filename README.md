# CCTV Alteration via Background-Locking for Commercial Property Theft

SWE 417, Project 11: a dataset of forged surveillance videos and a method that finds the forged part.

Asma Abdijebar Ali, Nursima Örgen, Zehranur Saraç, Yüksel Mert Kırdar, İsmail Dal

## Contents

| Path | What it is |
|---|---|
| [report/report.pdf](report/report.pdf) | Report (English), with its LaTeX source |
| [sunum/](sunum) | Slides, speaking notes and questions (Turkish) |
| [Proje11_Dataset_Tablosu.pdf](Proje11_Dataset_Tablosu.pdf) | What was done to each video (Turkish) |
| [ImageProcessingProject/code/](ImageProcessingProject/code) | Scripts that create, check and detect the forgeries |
| [ImageProcessingProject/results/](ImageProcessingProject/results) | Result tables, signals and figures |
| [ImageProcessingProject/README.txt](ImageProcessingProject/README.txt) | Dataset details, sources and how to run the code |

## Videos

The videos are too large for the repository. Download them from the [release page](https://github.com/ismaildal8240-sys/swe417-project11-background-locking/releases/tag/v1.0) and extract every zip inside `ImageProcessingProject/`:

| File | Contents |
|---|---|
| `authentic.zip` | 26 original videos |
| `manipulated.zip` | 26 forged videos |
| `masks.zip` | 26 mask videos (white = forged). Use VLC if your player cannot open them |
| `check.zip` | Side-by-side videos for a quick look |

`SHA256SUMS.txt` lists the checksum of every video.

## Result

On the 20 test videos the method reaches a frame-level F1 of 0.933. The best of three baselines from the literature reaches 0.662. The method misses 2 of 20 forged videos and wrongly reports 2 of 20 authentic videos.

## Sources and licences

- v01-v06 and the example images: [MEVA](https://mevadata.org/), CC BY 4.0. We cut the clips and created the forged versions.
- v16-v18: [CITIC-MTMC](https://doi.org/10.5281/zenodo.17512043), CC BY-NC-SA 4.0. Our forged versions of these videos have the same licence.
- All other videos were recorded by the group.

An AI assistant (Claude) helped with the code, the experiments and the report. No AI model was used to generate or change the videos.
