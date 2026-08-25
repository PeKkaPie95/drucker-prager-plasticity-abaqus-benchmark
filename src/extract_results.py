# extract_results.py  (v3 - final)
# Run with: abaqus python extract_results.py
import odbAccess, os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))

JOB_NAME = 'Job-1'
OUT_DIR  = os.path.join(ROOT_DIR, 'data') if os.path.exists(os.path.join(ROOT_DIR, 'data')) else os.path.join(SCRIPT_DIR, 'data')
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_X = 0.625   # x of representative element (quarter-point under footing)
TARGET_Y = 11.8    # y near top surface (domain depth = 12.0)

def extract():
    print("Opening ODB ...")
    possible_odb = [
        os.path.join(ROOT_DIR, 'abaqus', 'Job-1.odb'),
        os.path.join(SCRIPT_DIR, 'abaqus', 'Job-1.odb'),
        os.path.join(SCRIPT_DIR, 'Job-1.odb'),
        os.path.join(ROOT_DIR, 'Job-1.odb')
    ]
    odb_path = None
    for p in possible_odb:
        if os.path.exists(p):
            odb_path = p
            break
            
    if odb_path is None:
        raise IOError("Job-1.odb not found in abaqus/ or current folder.")
        
    odb  = odbAccess.openOdb(odb_path, readOnly=True)
    step = odb.steps['FootingLoad']
    print("Total frames : {}".format(len(step.frames)))

    # ----------------------------------------------------------------
    # Step 1: Find the element label nearest the target point
    # ----------------------------------------------------------------
    print("Finding representative element (x={}, y={}) ...".format(TARGET_X, TARGET_Y))
    frame1  = step.frames[1]
    LE_vals = frame1.fieldOutputs['LE'].values   # FieldValueSequence

    best_label = None
    best_inst  = None
    best_dist  = 1e18

    for val in LE_vals:
        if val.integrationPoint != 1:
            continue
        inst  = val.instance
        elem  = inst.elements[val.elementLabel - 1]
        nconn = elem.connectivity
        xs = [inst.nodes[n - 1].coordinates[0] for n in nconn]
        ys = [inst.nodes[n - 1].coordinates[1] for n in nconn]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        d  = (cx - TARGET_X)**2 + (cy - TARGET_Y)**2
        if d < best_dist:
            best_dist  = d
            best_label = val.elementLabel
            best_inst  = inst

    print("Target element : label={}, dist={:.4f} m".format(best_label, best_dist**0.5))

    # ----------------------------------------------------------------
    # Step 2: Loop all frames and pull LE + S for that element at IP-1
    # ----------------------------------------------------------------
    print("Extracting stress-strain history ({} frames) ...".format(len(step.frames)))
    rows = []

    for frame in step.frames:
        t = frame.frameValue
        try:
            LE_f = frame.fieldOutputs['LE'].values
            S_f  = frame.fieldOutputs['S'].values
        except KeyError:
            continue

        le = s = None
        for val in LE_f:
            if val.elementLabel == best_label and val.integrationPoint == 1:
                le = val.data
                break
        for val in S_f:
            if val.elementLabel == best_label and val.integrationPoint == 1:
                s = val.data
                break

        if le is None or s is None:
            continue

        # CPE4R / plane-strain field output ordering:
        # LE: [LE11, LE22, LE33, LE12]   (Voigt, tensor shear)
        # S : [S11,  S22,  S33,  S12]
        le11=le[0]; le22=le[1]; le33=le[2]; le12=le[3] if len(le)>3 else 0.0
        s11 = s[0]; s22 = s[1]; s33 = s[2]; s12 = s[3] if len(s)>3 else 0.0

        rows.append((t, le11, le22, le33, le12, s11, s22, s33, s12))

    # Write strain_history.txt
    strain_path = os.path.join(OUT_DIR, 'strain_history.txt')
    with open(strain_path, 'w') as f:
        f.write("Time,E11,E22,E33,E12,S11,S22,S33,S12\n")
        for r in rows:
            f.write("{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}\n".format(*r))
    print("Wrote {} rows -> {}".format(len(rows), strain_path))

    # ----------------------------------------------------------------
    # Step 3: Load-displacement (footing node U2 + RF2)
    # ----------------------------------------------------------------
    print("\nExtracting load-displacement from frames ...")
    ld_rows = []
    for frame in step.frames:
        t   = frame.frameValue
        try:
            RF_f = frame.fieldOutputs['RF'].values
            U_f  = frame.fieldOutputs['U'].values
        except KeyError:
            continue

        # Footing node: x=0, y=12.0 (symmetry axis, top surface)
        min_d_u = min_d_r = 1e18
        u2 = rf2 = None
        for val in U_f:
            nd = val.instance.nodes[val.nodeLabel - 1]
            cx, cy = nd.coordinates[0], nd.coordinates[1]
            d = cx**2 + (cy - 12.0)**2
            if d < min_d_u:
                min_d_u = d
                u2 = val.data[1]      # U2
        for val in RF_f:
            nd = val.instance.nodes[val.nodeLabel - 1]
            cx, cy = nd.coordinates[0], nd.coordinates[1]
            d = cx**2 + (cy - 12.0)**2
            if d < min_d_r:
                min_d_r = d
                rf2 = val.data[1]     # RF2
        if u2 is not None and rf2 is not None:
            ld_rows.append((t, u2, rf2))

    ld_path = os.path.join(OUT_DIR, 'load_displacement.txt')
    with open(ld_path, 'w') as f:
        f.write("Time,U2_m,RF2_N\n")
        for r in ld_rows:
            f.write("{:.6e},{:.6e},{:.6e}\n".format(*r))
    print("Wrote {} rows -> {}".format(len(ld_rows), ld_path))

    odb.close()
    print("\nExtraction complete!")

if __name__ == '__main__':
    extract()
