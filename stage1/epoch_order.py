"""Reorder intact first-pass updates for the optional second pass, independently of model outputs."""
from hashlib import sha256

SECOND_EPOCH_SEED = 20261203


def second_epoch_schedule(first, train, seed=SECOND_EPOCH_SEED):
    """Return global update numbers N+1..2N and their exact first-pass batch identities."""
    n = len(first)
    if not n or [row["update"] for row in first] != list(range(1,n+1)):
        raise ValueError("Expected an ordered complete first epoch")
    parents = {row["update"]: {train[k]["parent_uid"] for k in row["ids"] if train[k]["domain"] != "ui"}
               for row in first}
    # Move each quarter to a different learning-rate interval while retaining its mixture.
    count = min(4, n)
    quarters = [first[round(j*n/count):round((j+1)*n/count)] for j in range(count)]
    shift = 1 + seed % (count-1) if count > 1 else 0
    tail = [row["update"] for row in first[-2:]]
    output = []
    for quarter in quarters[shift:] + quarters[:shift]:
        blocks = [tuple(row["update"] for row in quarter[i:i+4]) for i in range(0,len(quarter),4)]
        while blocks:
            options = []
            for i, block in enumerate(blocks):
                for order in {block, block[::-1]}:
                    # Avoid consecutive or one-step-separated exposures of the same real parent when possible.
                    adjacent = len(parents[tail[-1]] & parents[order[0]])
                    near = len(parents[tail[-2]] & parents[order[0]]) if len(tail)>1 else 0
                    if len(order)>1:
                        near += len(parents[tail[-1]] & parents[order[1]])
                    key = sha256(f"{seed}|{','.join(map(str,order))}".encode()).digest()
                    options.append((adjacent,near,key,i,order))
            _,_,_,i,chosen = min(options)
            del blocks[i]
            for idx in chosen:
                output.append(first[idx-1] | {"update":n+len(output)+1, "first_epoch_update":idx})
            tail = (tail+list(chosen))[-2:]
    return output
