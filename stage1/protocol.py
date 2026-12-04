from itertools import groupby
import math
ONSET=.80
ACTIVITY=.45
MIN_SEPARATION_S=.32
PAD_S=.40
MAX_FOCI=2
PAIR_COUNT=5


def proposals(grid, mask, onset, activity, duration, peak_cells, morphology):
    if not len(grid)==len(mask)==len(onset)==len(activity) or any(not 0<=p<=1 for p in (*onset,*activity)):
        raise ValueError("Invalid proposal inputs")
    peaks=[]
    for idx in peak_cells(onset,mask):
        if not any(abs(grid[idx]-grid[k])<MIN_SEPARATION_S for k in peaks):
            peaks.append(idx)
    segments=[]
    hot=morphology([p>=ACTIVITY for p in activity],mask)
    for active, group in groupby(range(len(hot)),lambda j:hot[j]):
        ix=list(group)
        if active:
            lo, hi=grid[ix[0]],min(duration,grid[ix[-1]]+.04)
            if lo<hi:
                segments.append({"interval_s":[lo,hi],"score":sum(activity[j] for j in ix)/len(ix),"type":"activity","onset_peaks":[]})
    combined=list(segments)
    for i in peaks:
        point={"t_s":grid[i],"p":onset[i],"cell":i}
        covering=next((r for r in segments if r["interval_s"][0]<=grid[i]<r["interval_s"][1]),None)
        if covering is not None:
            covering["onset_peaks"].append(point)
            covering["score"]=max(covering["score"],onset[i])
        else:
            combined.append({"interval_s":[grid[i],None],"score":onset[i],"type":"onset","onset_peaks":[point]})
    ordered=sorted(combined,key=lambda r:(-r["score"],r["type"]!="onset",r["interval_s"][0]))
    return {"onset_before_nms":list(peak_cells(onset,mask)),"onset_after_nms":peaks,
            "ordered":ordered,"selected":ordered[:MAX_FOCI]}


def focused_pairs(pts, indices, duration, intervals, uniform, distribute_pairs):
    if not 1<=len(intervals)<=MAX_FOCI or len(uniform)!=PAIR_COUNT:
        raise ValueError("Focus count or original Across capacity differs")
    global_pairs, used=distribute_pairs(pts,indices,(0.,duration/2,duration))
    if len(global_pairs)!=3:
        raise ValueError("Cannot preserve three distinct global frame pairs")
    recorded={i:{"origin":"global","focus_index":None} for i in global_pairs}
    desired=[]
    for n,(start,end) in enumerate(intervals):
        if not 0<=start<=duration or end is not None and not start<=end<=duration:
            raise ValueError("Focus is outside the observed video")
        stop=start if end is None else end
        anchors=[(start+stop)/2]
        if len(intervals)==1:
            anchors=[start+(stop-start)*j/3 for j in (1,2)] if stop>start else [max(0,start-.12),min(duration,start+.12)]
        for t in anchors:
            wish,_=distribute_pairs(pts,indices,[t],used)
            if wish:
                i=wish[0]
                center=(pts[i]+pts[i+1])/2
                if start-PAD_S<=center<=stop+PAD_S:
                    used.update((i,i+1))
                    recorded[i]={"origin":"focus","focus_index":n,"target_s":t}
                    continue
            desired.append((n,t))
    if desired:
        choices=[sum((pts[j],pts[j+1]))/2 for j in uniform if j not in recorded]
        for t in choices:
            if len(recorded)==PAIR_COUNT:
                break
            added,used=distribute_pairs(pts,indices,[t],used)
            if added:
                recorded[added[0]]={"origin":"uniform_fill","focus_index":None}
    if len(recorded)!=PAIR_COUNT:
        raise ValueError("Could not fill five nonduplicated pairs")
    return [(i,recorded[i]) for i in sorted(recorded)]
