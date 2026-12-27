# Be ready to explain
- **Split by video:** neighbouring frames are near copies, so mixing them leaks test data.
- **Fine-tuning:** start from COCO weights and adapt them to your classes with little data.
- **IoU:** overlap area divided by combined area; decides if a box is correct.
- **Precision / recall:** how many detections were right / how many objects were found.
- **Tracking:** ByteTrack links boxes across frames, also using low-score ones to keep IDs.
  (Here detections below the 0.4 threshold are dropped first; try lowering it.)
- **Line crossing:** a side change counts once; a dead zone absorbs jitter.
- **Why count error too:** good mAP can still give wrong counts if IDs switch.

## Interview questions
1. Data: why could a random frame split give a misleadingly high mAP?
2. Training: when would you favour recall over precision here?
3. Counting: what happens if a track ID changes just before the line, or just after it?
4. Evaluation: why can total counts match while the system is still wrong?
5. App: when would you replace BackgroundTasks with a job queue?
