import numpy as np
from eval_utils import average_precision_50, iou_one_to_many

gts = {"a": [[0,0,10,10],[20,20,30,30]], "b": [[0,0,10,10]]}
# perfect predictions -> AP 1
perfect = [("a",0.9,[0,0,10,10]),("a",0.8,[20,20,30,30]),("b",0.7,[0,0,10,10])]
ap,n = average_precision_50(perfect, gts); print("perfect", round(ap,3), n); assert abs(ap-1)<1e-9 and n==3
# no predictions -> 0
assert average_precision_50([], gts)[0] == 0
# duplicate prediction on same gt counts as FP, all found -> still ~1? (dup ranked last)
dup = perfect + [("a",0.1,[0,0,10,10])]
print("dup last", round(average_precision_50(dup, gts)[0],3))
# high-confidence false positive first lowers AP
fp_first = [("b",0.99,[50,50,60,60])] + perfect
ap2 = average_precision_50(fp_first, gts)[0]; print("fp first", round(ap2,3)); assert ap2 < 1
# half found
half = [("a",0.9,[0,0,10,10])]
ap3 = average_precision_50(half, gts)[0]; print("1/3 recall", round(ap3,3)); assert 0.3 < ap3 < 0.36
# empty gt class -> nan
assert np.isnan(average_precision_50(perfect, {})[0])
assert abs(iou_one_to_many(np.array([0,0,10,10.]), [[5,0,15,10]])[0] - 1/3) < 1e-9
print("ALL TESTS PASS")
