from real_data import coefficient

def calibrated_coefficient(joint, matrix, g, k, params, pilot_seed, fold_seed, target):
    pilot=coefficient(joint["pilot"],g,params,pilot_seed)
    calibrated=matrix.copy()
    calibrated[:,k-1]+=matrix[:,:k-1] @ (target-pilot)
    return coefficient(calibrated,g,params,fold_seed)
