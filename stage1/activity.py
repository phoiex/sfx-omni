"""80 ms activity morphology on valid source spans."""


def runs(bits):
    start=0
    while start<len(bits):
        end=start+1
        while end<len(bits) and bits[end]==bits[start]:
            end+=1
        yield start,end,bits[start]
        start=end


def morphology(hot, video):
    hot = [h and valid for h,valid in zip(hot,video,strict=True)]
    # Work separately in each contiguous observed video block. Annotation
    # holes do not split blocks or affect the morphology.
    for left,right,is_video in runs(video):
        if not is_video:
            continue
        span=hot[left:right]
        for a,b,on in list(runs(span)):
            if not on and 0<a<b<len(span) and b-a<=2:
                span[a:b]=[True]*(b-a)
        for a,b,on in list(runs(span)):
            if on and b-a<=2:
                span[a:b]=[False]*(b-a)
        hot[left:right]=span
    return hot
