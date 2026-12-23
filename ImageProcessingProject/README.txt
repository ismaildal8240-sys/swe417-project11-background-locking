SWE 417 - Project 11
CCTV Alteration via Background-Locking for Commercial Property Theft
Dataset of 26 authentic videos, 26 forged videos and 26 binary mask videos

Group: Asma Abdijebar Ali, Nursima Örgen, Zehranur Saraç, Yüksel Mert Kırdar, İsmail Dal


1. FOLDERS
   authentic/     vXX.avi or vXX.mp4   original videos
   manipulated/   vXX_fake.mp4         forged videos (H.264, CRF 18)
   masks/         vXX_mask.avi         ground-truth masks (lossless FFV1)
   code/          scripts and settings.csv
   labels.csv     one row per forged video
   Video numbers are not consecutive: unsuitable recordings were removed.
   Some players cannot open the FFV1 masks. VLC can.


2. FORGERY
   The time range in which a person is visible is covered with footage of the
   same scene taken while it was empty. The range starts 1 s before the person
   enters and ends 1 s after the person leaves.
     scope    full   = the whole frame is replaced
              region = only the rectangle the person moves through is replaced
     source   frame  = one frozen frame
              loop   = a 1.5 s empty clip, repeated
     noise    none, gaussian, poisson (Gaussian noise whose standard deviation
              grows with the square root of brightness), or real (sensor noise
              taken from 1 s of empty frames, repeated)
   No AI model is used to create the forgeries. The region is found with
   background differencing, thresholding and morphological opening.
   All 26 combinations of settings are different (see code/settings.csv).


3. MASKS AND LABELS
   Mask pixel 255 = forged, 0 = authentic. Resolution and frame count equal
   those of the forged video. forged_start_frame and forged_end_frame in
   labels.csv are zero-based and inclusive.
   We created all masks and labels ourselves. No labels of the source datasets
   are used.


4. SOURCES
   v01-v06   MEVA dataset, cut without re-encoding (ffmpeg -c copy)
     v01  2018-03-05.10-05-01.10-10-01.school.G423.r13.avi
     v02  2018-03-07.10-00-01.10-05-01.school.G419.r13.avi
     v03  2018-03-07.17-30-00.17-35-00.admin.G329.r13.avi
     v04  2018-03-09.10-15-01.10-20-01.hospital.G301.r13.avi
     v05  2018-03-07.11-05-00.11-10-00.admin.G326.r13.avi
     v06  2018-03-07.16-55-01.17-00-01.school.G420.r13.avi
     Licence: CC BY 4.0
     K. Corona, K. Osterdahl, R. Collins, A. Hoogs, "MEVA: A Large-Scale
     Multiview, Multimodal Video Dataset for Activity Detection", WACV 2021,
     pp. 1060-1068. https://mevadata.org/

   v07, v10, v11, v12, v14   recorded by us with a Realme phone

   v16-v18   CITIC-MTMC dataset, capture 1 (cameras HallSeg, PF, Showroom)
     Licence: CC BY-NC-SA 4.0 for the videos (the MIT licence covers only the
     source code of that dataset). Our forged versions of v16-v18 are therefore
     shared under CC BY-NC-SA 4.0 as well.
     Dataset DOI: 10.5281/zenodo.17512043
     A. Carro-Lagoa, V. Barral, M. Gonzalez-Lopez, C. J. Escudero, L. Castedo,
     "Multicamera edge-computing system for persons indoor location and
     tracking", Internet of Things, vol. 24, 100940, 2023.
     https://doi.org/10.1016/j.iot.2023.100940

   v20-v24, v26-v28, v30, v32, v34, v35   recorded by us with iPhones


5. NOTES
   - The audio tracks of the iPhone videos were removed without re-encoding the
     picture (ffmpeg -c:v copy).
   - Some locations appear more than once. These are separate recordings of
     separate events, not copies:
       living room: v07, v10, v11 (different angles)
       room 1: v23, v24        room 2: v20, v21
       staircase: v26, v27, v32        landing: v28, v34, v35
   - The phone videos were recorded in homes, a dormitory and similar buildings,
     not in a warehouse or shop. The forgery technique is the same.
   - v22, v23 and v24 are HDR (HLG, 10 bit). The forged versions are 8-bit
     H.264, so their colours look different from the originals and bright areas
     are clipped. This affects the whole forged video, not only the forged part.
   - The phone was not perfectly still in v07, v10, v11, v12 and v14. For these
     videos the frozen image is aligned to the real frames before and after the
     forged range (column "aligned" in labels.csv).
   - v17: the corridor light changes during the forged range. We kept this on
     purpose.
   - v26: the forged range covers about 63 % of the video, because two people
     go down the stairs and come back later.


6. HOW TO RUN
   Requirements: Python 3, ffmpeg on PATH,
                 pip install opencv-python numpy matplotlib
   Check the dataset (inside this folder):
     python code/check_dataset.py            checks and side-by-side videos
     python code/check_dataset.py --fast     checks only
   Create the forgeries (in a folder holding the original videos and settings.csv):
     python forge.py settings.csv
   code/find_times.py suggests entry and exit times for new recordings.
   Detection (inside this folder, also needs: pip install av PyWavelets):
     python code/method1_noise.py                    Method 1 alone, with heat maps
     python code/features.py CACHE                   signals of the forged videos
     python code/features.py CACHE --set authentic   signals of the originals
     python code/evaluate.py CACHE                   all methods, tables
     python code/plots.py                            figures (results/final)
   All parameters were chosen on v01-v06. The other 20 videos are the test set.
   Do not open settings.csv in Excel: it can turn 1.5 into a date.
