with open("MOT_Track.txt", "r") as fin, open("gt.txt", "w") as fout:
    for line in fin:
        p = line.strip().split(",")
        frame, tid, x, y, w, h = p[:6]
        fout.write(f"{frame},{tid},{x},{y},{w},{h},1,1,1\n")