# F1 telemetry from OpenF1 was used in this project
# When a session is live, which is defined as 30 mins before or after any live F1 session,
# the code will be say 'unathorized' and fail to run.


import numpy as np
import matplotlib.animation as animation # needed for track animation
import matplotlib.pyplot as plt # needed for track plot
from scipy.optimize import root_scalar # Needed for brake-iterative methods
from time import perf_counter # needed for set FPS in animation
from math import pi
from math import sqrt
from scipy.optimize import fsolve
import sympy as sp
from shapely.geometry import LineString, box
from shapely.affinity import rotate, translate
from pathlib import Path # use to save and use Open F1 data offline


# For compiling open F1 data
from urllib.request import urlopen # from OpenF1 to extract the F1 data
import json # from OpenF1 to extract the F1 data
from collections import defaultdict # used to conver the F1 data into a list




# Conditional execution
# Independent if statements can all execute.
# An if/elif chain executes the first matching branch.


# Gear speed thresholds (not gear ratios)
# Dataset label: Monza 2025. Shift Limits chosen by a variety of 2025 onboards (constant gear ratios) 
Gear = 1 # Initial gear
G_1_Limit = 112 * 0.277778 # Limit of Gear 1 converted Pfrom kph to m/s
G_2_Limit = 141 * 0.277778 # Limit of Gear 2 converted from kph to m/s
G_3_Limit = 184 * 0.277778 # Limit of Gear 3 converted from kph to m/s
G_4_Limit = 209 * 0.277778 # Limit of Gear 4 converted from kph to m/s
G_5_Limit = 237 * 0.277778 # Limit of Gear 5 converted from kph to m/s
G_6_Limit = 267 * 0.277778 # Limit of Gear 6 converted from kph to m/s
G_7_Limit = 297 * 0.277778 # Limit of Gear 7 converted from kph to m/s
G_8_Limit = float('inf')
t_shift = 0.003
t_thr_ramp_up = 0.125
t_thr_ramp_down = 0.075 
t_br_ramp_up = 0.38
t_br_ramp_down = 0.19
shift_start_time = 0
shift_end_time = 0


gear_ranges = {
    1: (0, G_1_Limit),
    2: (G_1_Limit, G_2_Limit),
    3: (G_2_Limit, G_3_Limit),
    4: (G_3_Limit, G_4_Limit),
    5: (G_4_Limit, G_5_Limit),
    6: (G_5_Limit, G_6_Limit),
    7: (G_6_Limit, G_7_Limit),
    8: (G_7_Limit, 500) # Used 500 m/s as an arbitrary upper limit for Gear 8, since it is the highest gear and has no defined upper limit.
}

# Vehicle Dynamics
CG_z = 0.3 # center of gravity height
wheelbase = 3.4 # Assumed wheelbase (m)
car_width = 1.8 # Assumed width for track-width estimates (m)
front_tire_width = 0.360 # Assumed front tire width (m)
rear_tire_width = 0.455 # Assumed rear tire width (m)
front_track_width = car_width - 2*(front_tire_width/2) # Estimated front track width (m)
front_track_width = car_width - 2*(rear_tire_width/2) # TODO: overwrites front_track_width; intended rear track width.
front_wb = 0.4535 # front weight distribution
front_bb = 0.6 # front brake bias
rear_wb = 1 - front_wb # rear weight distribution
rear_bb = 1 - front_bb # rear brake distribution
a = rear_wb * wheelbase # CG-to-front-axle distance (m); a is reused for acceleration.
# CG location follows the static axle-load split.
b = front_wb * wheelbase # CG-to-rear-axle distance (m)


m = 800 # Assumed vehicle mass including driver (kg)
T = 575 # Assumed constant engine torque (N m)


# Define Track. Assumes 90 deg corners
r_centerline = 250   # centerline radius of each corner
d_wall = 1 # distance from center of the car to the track boundaries
total_track_width = 20 # width of entire track in meters
track_width = total_track_width - (2*d_wall) # Available track_width
r_inside_line = r_centerline - (track_width / 2) # 250 - (18/2) = 250 - 9 = 241
r = r_inside_line + (2 + sqrt(2))*track_width # racing line radius of the corner.

L_reduction = (1 + sqrt(2))*track_width
L = 500  # Length of straights (mini). Long straights are 2*L
xf_a = L - L_reduction  # start finish line to turn 1
xf_b = xf_a + 0.25 * (2*pi*r) # Straight + turn 1
xf_c = xf_b + L - 2*L_reduction # Turn 1 + mini straight
xf_d = xf_c + 0.25 * (2*pi*r) # 500 m straight + Turn 2
xf_e = xf_d + 2*L - 2*L_reduction # Turn 2 + 1000 m back straight
xf_f = xf_e + 0.25 * (2*pi*r) # Back-straight + Turn 3
xf_g = xf_f + L - 2*L_reduction # Turn 3 + Mini straight
xf_h = xf_g + 0.25 * (2*pi*r) # Mini straight + Turn 4
xf_i = xf_h + L - L_reduction # End of lap straight


# Braking Zone Data
d_brake_a = 0 # Initial guess for braking distance
d_brake_b = 0
d_brake_c = 0
d_brake_d = 0

# errors
e = 1e-3 # Successive lap-time tolerance (s)
e_braking_distance = 5e-2 # Initial braking-distance tolerance (m)
e_entry_speed = 0.277778 / 2 # Total accepted entry-speed band:  
dx_braking = 100 # Legacy braking-distance increment (m)


# Braking Info
g = 9.81 # acceleration due to gravity in m/s^2
G = 5 # Reference braking acceleration in g


# Incorporate Rolling Resistance
W = m * g # Vehicle weight (N)
c = 0.02 # coefficient of rollung resistance
F_rr = c * W # Rolling Resistance Force


# Incorporate Drag
rho = 1.225 # air density in kg/m^3
Cd = (0.7922 + 0.8296 + 0.8178 + 0.8066 + 0.7913 + 0.8038) / 6 # average of all 6 Cd values from research paper
Cl = (1.6559 + 1.9034 + 1.7446 + 1.8906 + 1.9925 + 2.1195) / 6 # average of all 6 Cl values from research paper
A_frontal = 1.0 # frontal area in m^2\


# Incorporate Grip Limit
thr = 0 # initialize throttle
br = 1 # initialize brake


# Initial force estimates


v = 0.1 # initialization of velocity
W_front = W * front_wb # weight on front wheels
W_rear = W * rear_wb # weight on rear wheels
mew = 1.6 # Peak friction coefficient between tire and road
F_front_downforce = front_wb * (0.5 * rho * v**2 * Cl * A_frontal) # Front downforce (N); aero split matches static weight split.
F_rear_downforce = rear_wb * (0.5 * rho * v**2 * Cl * A_frontal) # Rear downforce (N); aero split matches static weight split.
F_front_tires_max = mew * (W_front + F_front_downforce)  # Axle friction capacity: mu times normal load (N).
F_rear_tires_max = mew * (W_rear + F_rear_downforce)  # Axle friction capacity: mu times normal load (N).
F_c_front = front_wb * (m*v**2) / r # centripetal forces based on cornering radius
F_c_rear = rear_wb * (m*v**2) / r
a_front_longitudinal_max = F_front_tires_max / m
a_front_longitudinal_min = -(F_front_tires_max / (front_bb * m))
a_rear_longitudinal_max = F_rear_tires_max / m
a_rear_longitudinal_min = - (F_rear_tires_max / (rear_bb * m))
v_max_cornering = ( (mew*g) / ((1/r) - ((0.5*mew*rho*A_frontal*Cl)/m) ) ) ** 0.5 # Pure-lateral limit; assumes matching aero and weight balance.
a_front_cornering_max = (F_front_tires_max - F_c_front) / m
a_front_cornering_min = - (F_front_tires_max - F_c_front) / (front_bb * m)
a_rear_cornering_max = (F_rear_tires_max - F_c_rear) / m
a_rear_cornering_min = - (F_rear_tires_max - F_c_rear) / (rear_bb * m)

# unknown variables

F_front_braking = sp.symbols("F_front_braking", positive=True) # unknown symbolic variable
F_rear_braking = sp.symbols("F_rear_braking", positive=True) # unknown symbolic variable


F_rear_braking_eq = 0.5 * ( (m*g / CG_z) * sp.sqrt(b**2 + ((4*CG_z*wheelbase) / (m*g) ) * F_front_braking ) - ( (m*g*b / CG_z) + F_front_braking ))

eq1 = sp.Eq(F_rear_braking, F_rear_braking_eq) # left side = right side

eq2 = sp.Eq( F_front_braking / (F_front_braking + F_rear_braking), front_bb) # Enforce the front brake-force fraction.

print("Equation 1:")
sp.pprint(eq1)  # print displays a readable mathematical layout

print("\nEquation 2:")
sp.pprint(eq2)

solutions = sp.solve( 
    [eq1, eq2], # 2 equations to satisfy
    [F_front_braking, F_rear_braking], # 2 unknowns to solve for
    dict = True) # return each solution as {Symbol: Value}

print("\nSolutions:")
print(solutions)


if len(solutions) != 1:
    raise ValueError(
        f"Expected one positive solution, but found {len(solutions)}."
    )

solution = solutions[0]  # Select the first—and here, only—solution
# Extract both numerical answers before overwriting either symbol.
front_force_value = float(solution[F_front_braking])
rear_force_value = float(solution[F_rear_braking])

# Store the numerical values for use in the simulation.
F_front_braking = front_force_value
F_rear_braking = rear_force_value


# Initialize.
dt = 0.0015 # Initial timestep (s); coarse steps may miss the speed band.

# Solve for top speed at end of straight and time taken
# Governing Equations
# F = m*a
# P = F*v
# Drive power is not net accelerating power.
# Net acceleration also includes resistance and braking.
# Start with a small velocity


# P (Watts) = (RPM * 2pi * Torque (N-m) ) / 60


# Define Track
# start finish straight is 1000 m
# 250 m radius 90 deg corner (Turn 1)
# 500 m straight
# 250 m radius 90 deg corner (Turn 2)
# 1000 m back straight
# 250 m radius corner (Turn 3)
# 500 m straight
# 250 m radius corner (Turn 4)
# Start/finish line starts 500 m into start/finish straight

# Upshifting and Downshifting Logic
def GearShift(v, Gear, t, shift_start_time, shift_end_time, thr, br, silent=True): # Suppress shift messages.
    # Shift time is added without integrating motion.
    
    # Return early ONLY while a shift is underway.
    if shift_start_time <= t < shift_end_time:
        return Gear, t, shift_start_time, shift_end_time


    # Upshifting Logic
    if v >= G_1_Limit and Gear == 1 and thr > 0: # Upshift when acceleration is positive.
        Gear = 2 # Upshift from Gear 1 to gear 2
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Upshifted to Gear 2 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time

    if v >= G_2_Limit and Gear == 2 and thr > 0: # Upshift when acceleration is positive.
        Gear = 3 # Upshift from Gear 2 to gear 3
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Upshifted to Gear 3 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time
    
    if v >= G_3_Limit and Gear == 3 and thr > 0: # Upshift when acceleration is positive.
        Gear = 4 # Upshift from Gear 3 to gear 4
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Upshifted to Gear 4 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time

    if v >= G_4_Limit and Gear == 4 and thr > 0:
        Gear = 5 # Upshift from Gear 4 to gear 5
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Upshifted to Gear 5 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time

    if v >= G_5_Limit and Gear == 5 and thr > 0:
        Gear = 6 # Upshift from Gear 5 to gear 6
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Upshifted to Gear 6 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time

    if v >= G_6_Limit and Gear == 6 and thr > 0:
        Gear = 7 # Upshift from Gear 6 to gear 7
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Upshifted to Gear 7 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time

    if v >= G_7_Limit and Gear == 7 and thr > 0:
        Gear = 8 # Upshift from Gear 7 to gear 8
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Upshifted to Gear 8 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time

    # Downshifting Logic
    if v <= G_7_Limit and Gear == 8 and br > 0: # Downshift when acceleration is negative.
        Gear = 7 # Downshift to gear 7.
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Downshifted to Gear 7 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time

    if v <= G_6_Limit and Gear == 7 and br > 0: # Downshift when acceleration is negative.
        Gear = 6 # Downshift to gear 6.
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Downshifted to Gear 6 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time

    if v <= G_5_Limit and Gear == 6 and br > 0: # Downshift when acceleration is negative.
        Gear = 5 # Downshift to gear 5.
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Downshifted to Gear 5 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time

    if v <= G_4_Limit and Gear == 5 and br > 0: # Downshift when acceleration is negative.
        Gear = 4 # Downshift to gear 4.
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Downshifted to Gear 4 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time

    if v <= G_3_Limit and Gear == 4 and br > 0: # Downshift when acceleration is negative.
        Gear = 3 # Downshift to gear 3.
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Downshifted to Gear 3 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time

    if v <= G_2_Limit and Gear == 3 and br > 0: # Downshift when acceleration is negative.
        Gear = 2 # Downshift to gear 2.
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Downshifted to Gear 2 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time

    if v <= G_1_Limit and Gear == 2 and br > 0: # Downshift when acceleration is negative.
        Gear = 1 # Downshift to gear 1.
        shift_start_time = t
        shift_end_time = shift_start_time + t_shift
        if not silent: # only prints when Silent = False
            print('Downshifted to Gear 1 at time ' + str(t) + ' seconds.')
        return Gear, t, shift_start_time, shift_end_time

    return Gear, t, shift_start_time, shift_end_time


# Variable power through RPM range.

cache_path = Path(__file__).resolve().with_name(
    "openf1_car_data_9912_driver_1.json"
)
with cache_path.open("r", encoding="utf-8") as file:
    F1_data = json.load(file)

# print(json.dumps(F1_data, indent=4))
# print(len(F1_data))
# print(F1_data[0]["date"])
# print(F1_data[-1]["date"])

rpm_by_gear_speed = defaultdict(list)

for sample in F1_data:
    if sample["brake"] == 0 and sample["n_gear"] >= 1 and sample["throttle"] > 0: # if this criteria is met
        key = (sample["n_gear"], sample["speed"])
        rpm_by_gear_speed[key].append(sample["rpm"])
    else:  # if not, keep looping. Don't add that data set
        continue

avg_rpm_by_gear_speed = {}

for key in rpm_by_gear_speed: 
    rpm_list = rpm_by_gear_speed[key]
    avg_rpm_by_gear_speed[key] = round(sum(rpm_list) / len(rpm_list), 0) # rounds to 0 decimal places

speed_list = {}
rpm_list = {}

for Gear in range(1, 9): # 1 - 8
    keys_for_gear = sorted(key for key in avg_rpm_by_gear_speed if key[0] == Gear)
    speed_list[Gear] = np.array([key[1] for key in keys_for_gear])
    rpm_list[Gear] = np.array([avg_rpm_by_gear_speed[key] for key in keys_for_gear])

def Power(v, Gear):
    speed = v * 3.6
    RPM = np.interp(speed, speed_list[Gear], rpm_list[Gear])
    return RPM

# throttle function. Use elif so only one can be true at same time
def throttle(a_longitudinal_rear, x, t, v, a_rear_longitudinal_max, a_rear_cornering_max, thr, dt): # Return throttle command (0 to 1) from state and track position. 
    # Since the solution is a function of previous throttle results and dt, those must also be included
    # Use current grip limits passed as arguments.
    if t <= 0:     # Initial throttle condition
        thr = 0 # Throttle off
    elif t > 0 and x <= (xf_a - d_brake_a):     # Straight 1 (first half) Grip Limit Before Braking Zone
        if a_longitudinal_rear > a_rear_longitudinal_max:
            thr = max(0, thr - dt / t_thr_ramp_down) # Reduce the reset command to 0.99; not cumulative.
        else: 
            thr = min(1, thr + dt / t_thr_ramp_up)
        # for dt = 1, 0 + 1 / 0.125 = 8)
        # for dt = 0.01, 0 + 0.01 / 0.125 = 0.08
    elif t > 0 and x > (xf_a - d_brake_a) and x <= xf_a: # Straight 1 Braking Zone
        thr = max(0, thr - dt / t_thr_ramp_down)
    elif t > 0 and x > xf_a and x <= xf_b:  # Turn 1 Grip Limit
        if v > v_max_cornering or a_longitudinal_rear > a_rear_cornering_max:
            thr = max(0, thr - dt / t_thr_ramp_down)
        else: 
            thr = min(1, thr + dt / t_thr_ramp_up)
    elif t > 0 and x > xf_b and x <= (xf_c - d_brake_b):  # Straight 2 Grip Limit Before Braking Zone
        if a_longitudinal_rear > a_rear_longitudinal_max:
            thr = max(0, thr - dt / t_thr_ramp_down) # Reduce the reset command to 0.99; not cumulative.
        else: 
            thr = min(1, thr + dt / t_thr_ramp_up)
    elif t > 0 and x > (xf_c - d_brake_b) and x <= xf_c: # Braking Zone Approaching Turn 2
        thr = max(0, thr - dt / t_thr_ramp_down)
    elif t > 0 and x > xf_c and x <= xf_d:  # Turn 2 Grip Limit
        if v > v_max_cornering or a_longitudinal_rear > a_rear_cornering_max:
            thr = max(0, thr - dt / t_thr_ramp_down)
        else: 
            thr = min(1, thr + dt / t_thr_ramp_up)
    elif t > 0 and x > xf_d and x <= (xf_e - d_brake_c):  # Straight 3 Grip Limit Before Braking Zone
        if a_longitudinal_rear > a_rear_longitudinal_max:
            thr = max(0, thr - dt / t_thr_ramp_down) # Reduce the reset command to 0.99; not cumulative.
        else: 
            thr = min(1, thr + dt / t_thr_ramp_up)
    elif t > 0 and x > (xf_e - d_brake_c) and x <= xf_e: # Straight 3 Braking Zone
        thr = max(0, thr - dt / t_thr_ramp_down)
    elif t > 0 and x > xf_e and x <= xf_f:  # Turn 3 Grip Limit
        if v > v_max_cornering or a_longitudinal_rear > a_rear_cornering_max:
            thr = max(0, thr - dt / t_thr_ramp_down)
        else: 
            thr = min(1, thr + dt / t_thr_ramp_up)
    elif t > 0 and x > xf_f and x <= (xf_g - d_brake_d):  # Straight 4 Grip Limit Before Braking Zone
        if a_longitudinal_rear > a_rear_longitudinal_max:
            thr = max(0, thr - dt / t_thr_ramp_down) # Reduce the reset command to 0.99; not cumulative.
        else: 
            thr = min(1, thr + dt / t_thr_ramp_up)
    elif t > 0 and x > (xf_g - d_brake_d) and x <= xf_g: # Straight 4 Braking Zone
        thr = max(0, thr - dt / t_thr_ramp_down)
    elif t > 0 and x > xf_g and x <= xf_h:  # Turn 4 Grip Limit
        if v > v_max_cornering or a_longitudinal_rear > a_rear_cornering_max:
            thr = max(0, thr - dt / t_thr_ramp_down)
        else: 
            thr = min(1, thr + dt / t_thr_ramp_up)
    elif t > 0 and x > xf_h and x <= xf_i:  # Staright 1 (second-half) Grip Limit. End of Lap 1
        if a_longitudinal_rear > a_rear_longitudinal_max:
            thr = max(0, thr - dt / t_thr_ramp_down) # Reduce the reset command to 0.99; not cumulative.
        else: 
            thr = min(1, thr + dt / t_thr_ramp_up)
    else:
        print('Error. Throttle has failed because it was called without an appropriate if/else statement.') # Debug
    return thr


# brake pressure function
def braking(a_longitudinal_front, a_longitudinal_rear, x, thr, a_front_longitudinal_min, a_rear_longitudinal_min, br, dt): # Return normalized brake command (0 to 1).
    if x <= (xf_a - d_brake_a): # Straight 1 Before Braking Zone
        br = 0 # No braking while on a straight
    elif x >= (xf_a - d_brake_a) and x <= xf_a: # Straight 1 Braking Zone
        if thr > 0:
            br = 0
        else: 
            br = min(1, br + (dt/t_br_ramp_up) ) # 
            # sample Calc: Min(1, 0 + 1/0.38) = Min(1, 2.63) at dt = 1 second
            # sample Calc: Min(1, 0 + 0.01/0.38) = Min(1, 0.0263) at dt = 0.01 second
            if a_longitudinal_front < a_front_longitudinal_min or a_longitudinal_rear < a_rear_longitudinal_min:
                br = max(br - dt/t_br_ramp_down, 0) 
    elif x > xf_a and x <= (xf_b): # Turn 1 settings
        br = 0 # No commanded braking in corners.
    elif x > xf_b and x <= (xf_c - d_brake_b): # Straight 2 settings BEFORE braking zone
        br = 0 # No brake command.
    elif x > (xf_c - d_brake_b) and x <= xf_c: # Straight 2 Braking Zone
        if thr > 0:
            br = 0
        else: 
            br = min(1, br + (dt/t_br_ramp_up) ) # 
            # sample Calc: Min(1, 0 + 1/0.38) = Min(1, 2.63) at dt = 1 second
            # sample Calc: Min(1, 0 + 0.01/0.38) = Min(1, 0.0263) at dt = 0.01 second
            if a_longitudinal_front < a_front_longitudinal_min or a_longitudinal_rear < a_rear_longitudinal_min:
                br = max(br - dt/t_br_ramp_down, 0) 
    elif x > xf_c and x <= xf_d: # Turn 2 Settings
        br = 0
    elif x > xf_d and x <= (xf_e - d_brake_c): # Straight 3 BEFORE Braking Zone
        br = 0
    elif x > (xf_e - d_brake_c) and x <= xf_e: # Straight 3 Braking Zone
        if thr > 0:
            br = 0
        else: 
            br = min(1, br + (dt/t_br_ramp_up) ) # 
            # sample Calc: Min(1, 0 + 1/0.38) = Min(1, 2.63) at dt = 1 second
            # sample Calc: Min(1, 0 + 0.01/0.38) = Min(1, 0.0263) at dt = 0.01 second
            if a_longitudinal_front < a_front_longitudinal_min or a_longitudinal_rear < a_rear_longitudinal_min:
                br = max(br - dt/t_br_ramp_down, 0) 
    elif x > xf_e and x <= xf_f: # Turn 3 Settings
        br = 0
    elif x > xf_f and x <= (xf_g - d_brake_d): # Straight 4 Before Braking Zone.
        br = 0 # No brake command.
    elif x > (xf_g - d_brake_d) and x <= xf_g: # Braking Zone Before Turn 4
        if thr > 0:
            br = 0
        else: 
            br = min(1, br + (dt/t_br_ramp_up) ) # 
            # sample Calc: Min(1, 0 + 1/0.38) = Min(1, 2.63) at dt = 1 second
            # sample Calc: Min(1, 0 + 0.01/0.38) = Min(1, 0.0263) at dt = 0.01 second
            if a_longitudinal_front < a_front_longitudinal_min or a_longitudinal_rear < a_rear_longitudinal_min:
                br = max(br - dt/t_br_ramp_down, 0) 
    elif x > xf_g and x <= xf_h: # Turn 4 Settings
        br = 0
    elif x > xf_h and x <= xf_i: # Straight 1 (Second Half) Settings
        br = 0
    else:
        br = 0
        print('Braking was called at a point where it wasnt supposed to')
    return br

p_bar = 1.45 # Assumed tire pressure (bar)

def compute_forces(v, x): # Calculate forces and limits at the supplied speed.
    F_drag = 0.5 * rho * v**2 * Cd * A_frontal # Aerodynamic drag (N)
    F_front_downforce = front_wb * (0.5 * rho * v**2 * Cl * A_frontal) # Front downforce (N); aero split matches static weight split.
    F_rear_downforce = rear_wb * (0.5 * rho * v**2 * Cl * A_frontal) # Rear downforce (N); aero split matches static weight split.
    F_front_tires_max = mew * (W_front + F_front_downforce)  # Axle friction capacity: mu times normal load (N).
    F_rear_tires_max = mew * (W_rear + F_rear_downforce)  # Axle friction capacity: mu times normal load (N).
    v_max_cornering = ( (mew*g) / ((1/r) - ((0.5*mew*rho*A_frontal*Cl)/m) ) ) ** 0.5 # Pure-lateral limit; assumes matching aero and weight balance.

    if xf_a < x <= xf_b or xf_c < x <= xf_d or xf_e < x <= xf_f or xf_g < x <= xf_h: # if cornering segment
        F_c_front = front_wb * (m*v**2) / r # centripetal forces based on cornering radius
        F_c_rear = rear_wb * (m*v**2) / r
    else:
        F_c_front = 0
        F_c_rear = 0
    if F_c_front > F_front_tires_max or F_c_rear > F_rear_tires_max:
        raise RuntimeError(
        f"Corner grip exceeded: x={x:.9f} m, "
        f"v={v:.9f} m/s, v_max={v_max_cornering:.9f} m/s, "
        f"Cornering Radius is: {r} meters "
        f"front demand={F_c_front:.6f} N, "
        f"front capacity={F_front_tires_max:.6f} N")

    a_front_longitudinal_max = F_front_tires_max / m
    a_front_longitudinal_min = -(F_front_tires_max / (front_bb * m))
    a_rear_longitudinal_max = F_rear_tires_max / m
    a_rear_longitudinal_min = - (F_rear_tires_max / (rear_bb * m))
    F_front_long_available = sqrt(F_front_tires_max**2 - F_c_front**2)
    a_front_cornering_max = F_front_long_available / m
    a_front_cornering_min = - (F_front_long_available) / (front_bb * m)
    F_rear_long_available = sqrt(F_rear_tires_max**2 - F_c_rear**2)
    a_rear_cornering_max = F_rear_long_available / m
    a_rear_cornering_min = - (F_rear_long_available) / (rear_bb * m)
    v_kph = v * 3.6 # converts v from m/s to kph
    global p_bar
    c = 0.005 + (1 / p_bar) * (0.01 + 0.0095 * (v_kph / 100)**2) # rolling resistance formula
    F_rr = c*(W + F_front_downforce + F_rear_downforce)
    
    return F_drag, F_front_downforce, F_rear_downforce, F_front_tires_max, F_rear_tires_max, F_c_front, F_c_rear, F_rear_long_available, a_front_longitudinal_max, a_front_longitudinal_min, a_rear_longitudinal_max, a_rear_longitudinal_min, v_max_cornering, a_front_cornering_max, a_front_cornering_min, a_rear_cornering_max, a_rear_cornering_min, c, F_rr 


velocity_data = [] 
time_data = []
upshift_timing_data = []
a_data = []
x_linear_data = [] # Obtain linear x_data
Gear_data = []
thr_data = []
br_data = []
G_force_front_data = []
G_force_rear_data = []
G_force_front_limit_data = []
G_force_rear_limit_data = []
RPM_data = []

def car_trajectory_to_cartesian(distance_data): # convert path from 1D to 2D Coordinates
    Position = []
    # s = r * theta. >>> theta = s / r
    Origin_T1 = [track_width/2 - r, xf_a]
    Origin_T2 = [track_width/2 - r - L + 2*L_reduction, xf_a]
    Origin_T3 = [track_width/2 - r - L + 2*L_reduction, -xf_a]
    Origin_T4 = [track_width/2 - r, -xf_a]

    for x in distance_data:
        # x = linear distance traveled
        
        if x <= xf_a: # Straight 1 (first half) settings
            s = x
            coordinates = [track_width/2, s] 
            Position.append(coordinates)
        
        elif x > xf_a and x <= xf_b: # Turn 1 Settings. Needs an origin point, sin, and cos
            s = x - xf_a
            theta = 0*pi + (s / r) # from 0 to pi/2 
            coordinates = [Origin_T1[0] + r*np.cos(theta), Origin_T1[1] + r*np.sin(theta)]
            Position.append(coordinates)

        elif x > xf_b and x <= xf_c: # Straight 2 settings
            s = x - xf_b
            theta = pi/2
            coordinates = [Origin_T1[0] + r*np.cos(theta) - s, Origin_T1[1] + r*np.sin(theta)]
            Position.append(coordinates)

        elif x > xf_c and x <= xf_d: # Turn 2 Settings
            s = x - xf_c
            theta = (pi/2) + (s / r) # between 90 and 180 deg
            coordinates = [Origin_T2[0] + r*np.cos(theta), Origin_T2[1] + r*np.sin(theta)]
            Position.append(coordinates)

        elif x > xf_d and x <= xf_e: # Straight 3 settings
            s = x - xf_d
            theta = pi
            coordinates = [Origin_T2[0] + r*np.cos(theta), Origin_T2[1] + r*np.sin(theta) - s]
            Position.append(coordinates)

        elif x > xf_e and x <= xf_f: # Turn 3 settings
            s = x - xf_e
            theta = pi + (s / r) # between pi and 3pi/2
            coordinates = [Origin_T3[0] + r*np.cos(theta), Origin_T3[1] + r*np.sin(theta)]
            Position.append(coordinates)

        elif x > xf_f and x <= xf_g: # Straight 4 settings
            s = x - xf_f
            theta = 3*pi / 2
            coordinates = [Origin_T3[0] + r*np.cos(theta) + s, Origin_T3[1] + r*np.sin(theta)]
            Position.append(coordinates)

        elif x > xf_g and x <= xf_h: # Turn 4 settings
            s = x - xf_g
            theta = (3*pi / 2) + (s / r)
            coordinates = [Origin_T4[0] + r*np.cos(theta), Origin_T4[1] + r*np.sin(theta)]
            Position.append(coordinates)

        elif x > xf_h and x <= xf_i: # Straight 1 (second half) settings
            s = x - xf_h
            theta = 2*pi
            coordinates = [Origin_T4[0] + r*np.cos(theta), Origin_T4[1] + r*np.sin(theta) + s]
            Position.append(coordinates)

        else: 
            raise ValueError("Car's trajectory is trying to be drawin off the racing line. Fix it")
    return Position

def stationary_track_to_cartesian(distance_data):
    r = r_centerline # all computations use centerline r, 
    xf_a = L  # start finish line to turn 1
    xf_b = xf_a + 0.25 * (2*pi*r) # Straight + turn 1
    xf_c = xf_b + L # Turn 1 + 500 m mini straight
    xf_d = xf_c + 0.25 * (2*pi*r) # 500 m straight + Turn 2
    xf_e = xf_d + 2*L # Turn 2 + 1000 m back straight
    xf_f = xf_e + 0.25 * (2*pi*r) # Back-straight + Turn 3
    xf_g = xf_f + L # Turn 3 + Mini straight
    xf_h = xf_g + 0.25 * (2*pi*r) # Mini straight + Turn 4
    xf_i = 6*L + 2*pi*r_centerline # End of lap straight. DOn't do xf_h + 500, lets get it exact so no rounding errors

    # s represents distance travveled in each segment. x is the total distance traveled along the track
    # Pre-compute values that can then be used to calculate the x and y coordinates of the car at any point along the track
    P0 = (0, 0) # Start of track where P0[0] = x-coordinate and P0[1] = y-coordinate
    Pa = (0, L) # End of straight 1
    C1 = (-r, Pa[1]) # Center of Turn 1


    Pb = (-r, Pa[1] + r) # End of Turn 1 # y = L + r
    Pc = (Pb[0] - L, Pb[1]) # End of Straight 2
    C2 = (Pc[0], Pc[1] - r) # Center of Turn 2


    Pd = (Pc[0] - r, Pc[1] - r) # End of Turn 2
    Pe = (Pd[0], Pd[1] - 2*L) # End of Straight 3
    C3 = (Pe[0] + r, Pe[1]) # Center of Turn 3


    Pf = (C3[0] , C3[1] - r) # End of Turn 3
    Pg = (Pf[0] + L, Pf[1]) # End of Straight 4
    C4 = (Pg[0], Pg[1] + r) # Center of Turn 4


    Ph = (C4[0] + r, C4[1]) # End of Turn 4
    Pi = (0, Ph[1] + L) # End of Straight 1 (Second half. Start - finish straight.
    track_coordinates = []

    for x in distance_data:
        if x <= 0: # Initialize coordinates
            s = 0
            coordinates = [ P0[0], P0[1] ]
            track_coordinates.append(coordinates)

        elif x > 0 and x <= xf_a: # Straight 1
            s = x # Linear Distance Traveled in this segment
            coordinates = [P0[0],  P0[1] + s]
            track_coordinates.append(coordinates)
           
        elif x > xf_a and x <= xf_b: # Turn 1 Settings
            s = x - xf_a # Linear Distance Traveled in this segment
            theta = 0 + (s / r) # Track angle (rad): 0 to pi/2.
            # Turn 1 center: C1.
            coordinates = [C1[0] + r*np.cos(theta), C1[1] + r*np.sin(theta) ]
            track_coordinates.append(coordinates)
 
        elif x > xf_b and x <= xf_c: # Straight 2
            s = x - xf_b # Linear Distance Traveled in this segment
            coordinates = [ Pb[0] - s,  Pb[1] ] 
            track_coordinates.append(coordinates)

        elif x > xf_c and x <= xf_d: # Turn 2 Settings
            s = x - xf_c # Linear Distance Traveled in this segment
            theta = pi/2 + (s / r) # Track angle (rad): pi/2 to pi.
            # Turn 2 center: C2.
            coordinates = [ C2[0] + r*np.cos(theta), C2[1] + r*np.sin(theta) ]
            track_coordinates.append(coordinates)

        elif x > xf_d and x <= xf_e: # Straight 3
            s = x - xf_d # Linear Distance Traveled in this segment
            coordinates = [ Pd[0],  Pd[1] - s] 
            track_coordinates.append(coordinates)

        elif x > xf_e and x <= xf_f: # Turn 3 Settings
            s = x - xf_e # Linear Distance Traveled in this segment
            theta = pi + (s / r) # Track angle (rad): pi to 3*pi/2.
            # Turn 3 center: C3.
            coordinates = [ C3[0] + r*np.cos(theta), C3[1] + r*np.sin(theta) ]
            track_coordinates.append(coordinates)

        elif x > xf_f and x <= xf_g: # Straight 4
            s = x - xf_f # Linear Distance Traveled in this segment
            coordinates = [ Pf[0] + s, Pf[1] ]
            track_coordinates.append(coordinates)

        elif x > xf_g and x <= xf_h: # Turn 4 Settings
            s = x - xf_g # Linear Distance Traveled in this segment
            theta = (3*np.pi)/2 + (s / r) # Track angle (rad): 3*pi/2 to 2*pi.
            # Turn 4 center: C4.
            coordinates = [ C4[0] + r*np.cos(theta), C4[1] + r*np.sin(theta) ]
            track_coordinates.append(coordinates)

        elif x > xf_h and x <= xf_i: # Straight 1 (Second half)
            s = x - xf_h # Linear Distance Traveled in this segment
            coordinates = [ Ph[0], Ph[1] + s] 
            track_coordinates.append(coordinates)

        else: 
            raise ValueError("Track is trying to be exist where it's not supposed to. Fix it")

    return track_coordinates

def build_track_area(track_coordinates, total_track_width):
    centerline = LineString(track_coordinates)
    track_area = centerline.buffer(total_track_width / 2) # adds 

    return track_area
   
def build_car_polygon(X, Y, heading, wheelbase, car_width):
    # Make a rectangle centered at 0, 0, pointing along +X

    car = box(-wheelbase / 2, -car_width/2, wheelbase/2, car_width/2) # x_min, y_min, x_max, y_max
    car = rotate(car, heading, origin=(0, 0), use_radians=True)
    car = translate(car, xoff=X, yoff=Y)

    return car

def check_car_collision(track_area, car):
    if not track_area.contains_properly(car): # if any part of the car leaves the track
        raise ValueError("Car touches or crosses a track boundary. ")

    else:
        print("Car fits inside the track")

def update_data(v, t, g, x, Gear, thr, br, RPM, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual):
    velocity_data.append(v)
    time_data.append(t)
    G_force_front_data.append(a_global_front_actual / g)
    G_force_rear_data.append(a_global_rear_actual / g)
    G_force_front_limit_data.append(a_global_front_theoretical / g)
    G_force_rear_limit_data.append(a_global_rear_theoretical / g)
    x_linear_data.append(x)
    Gear_data.append(Gear)
    thr_data.append(thr)
    br_data.append(br)
    RPM_data.append(RPM)





def compute_acceleration_segments(v, x, t, a_longitudinal_front, a_longitudinal_rear, Gear, dt, shift_start_time, shift_end_time, thr, br, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min): # Advance one straight-line timestep.
    F_drag, F_front_downforce, F_rear_downforce, F_front_tires_max, F_rear_tires_max, F_c_front, F_c_rear, F_rear_long_available, a_front_longitudinal_max, a_front_longitudinal_min, a_rear_longitudinal_max, a_rear_longitudinal_min, v_max_cornering, a_front_cornering_max, a_front_cornering_min, a_rear_cornering_max, a_rear_cornering_min, c, F_rr  = compute_forces(v, x)

    
    # Standard Parameters
    Gear, t, shift_start_time, shift_end_time = GearShift(v, Gear, t, shift_start_time, shift_end_time, thr, br, silent=True) # Suppress shift messages.
    RPM = Power(v, Gear) # Get RPM  based on velocity and gear
    if RPM == 0: # Debug
        print('RPM was noted as 0 at time ' + str(t) + ' seconds.')

    thr_requested = throttle(a_longitudinal_rear, x, t, v, a_rear_longitudinal_max, a_rear_cornering_max, thr, dt) # Calculate throttle before braking.
    P_raw = ((RPM * 2 * 3.14159265359 * T) / 60)  # Power in Watts
    # F = P*thr / v
    # thr = F*v / P
    thr_max = max(0, F_rear_long_available*v / P_raw) # Use 0 to prevent a 0 or negative F_rear_long_available from crashing the simulation. 
    if thr_max <= 0:
        raise ValueError('Error: negative throttle was requested. Check if a gear selection produced negative RPM or if velocity is negative. .')
    thr = min(1, thr_requested, thr_max)
    P = P_raw*thr

    # Override calculated power while a shift is in progress.
    if t > shift_start_time and t <= shift_end_time:
        P = 0.0

    br_requested = braking(a_longitudinal_front, a_longitudinal_rear, x, thr, a_front_longitudinal_min, a_rear_longitudinal_min, br, dt)
    br_max = min(1.0,
                F_front_tires_max / F_front_braking,
                F_rear_tires_max / F_rear_braking)
    br = min(br_max, br_requested)
    F_front_brake = F_front_braking * br
    F_rear_brake = F_rear_braking * br
    F_brake = (F_front_braking + F_rear_braking) * br

    a_global_front_theoretical = F_front_tires_max / m
    a_global_rear_theoretical = F_rear_tires_max / m
    a_lateral_front = 0 # 0 bc it's a straight
    a_lateral_rear = 0 # Also bc it's a straight
    a_long_car = ((P/v) - F_drag - F_rr - F_brake) / m # Requested net longitudinal acceleration (m/s^2).
    a_long_front_tires = - F_front_brake / m
    a_long_rear_tires = ((P/v) - F_rear_brake) / m

    if a_long_car >= 0:
        a_longitudinal_front = min(a_long_front_tires, a_front_longitudinal_max) # Approximate traction upper bound on net acceleration.
        a_longitudinal_rear = min(a_long_rear_tires, a_rear_longitudinal_max) # Approximate traction upper bound on net acceleration.
    if a_long_car < 0:
        a_longitudinal_front = max(a_long_front_tires, a_front_longitudinal_min) # Approximate traction upper bound on net acceleration.
        a_longitudinal_rear = max(a_long_rear_tires, a_rear_longitudinal_min) # Approximate traction upper bound on net acceleration.

    a_global_front_actual = sqrt(a_longitudinal_front**2 + a_lateral_front**2)
    Grip_limit_tolerance = 1.001 # Allow a 0.1% tolerance for grip limit exceedance due to numerical errors.
    if a_global_front_actual > a_global_front_theoretical * Grip_limit_tolerance:
        raise ValueError(f"Front grip limit exceeded at {t:.6} seconds and at {x:.6} meters")
    a_global_rear_actual = sqrt(a_longitudinal_rear**2 + a_lateral_rear**2)
    if a_global_rear_actual > a_global_rear_theoretical * Grip_limit_tolerance:
        raise ValueError(f"Rear grip limit exceeded at {t:.6} seconds and at {x:.6} meters. Fix it")

    # Calculate throttle and brake commands.
    v += a_long_car * dt # Update velocity
    if v <= 1 and a_long_car < 0: # Debug negative velocity
        v = 1 # Numerical speed reset; not a physical standstill model.

    x += v * dt # Update position
    t += dt # Update time
    a_global_front_max = max(a_global_front_max, a_global_front_actual) # Update extrema each timestep.
    a_global_rear_max = max(a_global_rear_max, a_global_rear_actual) # Update extrema each timestep.
    a_global_front_min = min(a_global_front_min, a_global_front_actual)
    a_global_rear_min = min(a_global_rear_min, a_global_rear_actual) # Update extrema each timestep.



    # Track acceleration extrema in simulate().
    return v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear


def step_corner(min_power_per_gear, max_power_per_gear, v, a_longitudinal_front, a_longitudinal_rear, x, t, thr, br, Gear, shift_start_time, shift_end_time, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, dt):
    F_drag, F_front_downforce, F_rear_downforce, F_front_tires_max, F_rear_tires_max, F_c_front, F_c_rear, F_rear_long_available, a_front_longitudinal_max, a_front_longitudinal_min, a_rear_longitudinal_max, a_rear_longitudinal_min, v_max_cornering, a_front_cornering_max, a_front_cornering_min, a_rear_cornering_max, a_rear_cornering_min, c, F_rr  = compute_forces(v, x)

    if a_front_cornering_max < 0 or a_rear_cornering_max < 0 or a_front_cornering_min > 0 or a_rear_cornering_min > 0: 
        raise RuntimeError(
        f"GRIP CHECK, Lateral grip exceeded available grip. Troubleshoot below: \n"
        f"Front Grip Limit={F_front_tires_max:.9f} N; \n"
        f"Rear Grip Limit={F_rear_tires_max:.9f} N; \n"
        f"Requested Front Lateral Grip={F_c_front:.9f} N; \n"
        f"Requested Rear Lateral Grip={F_c_rear:.9f} N; \n"
        f"Local Speed={v:.9f} m/s; \n"
        f"Corner Limit={v_max_cornering:.9f} m/s \n"
        f"Throtle Position={thr} \n"
    )


    # Calculate throttle and brake commands.
    # Standard Parameters
    Gear, t, shift_start_time, shift_end_time = GearShift(v, Gear, t, shift_start_time, shift_end_time, thr, br, silent=True) # Suppress shift messages.
    RPM = Power(v, Gear) # Get RPM  based on velocity and gear
    if RPM == 0: # Debug
        print('RPM was noted as 0 at time ' + str(t) + ' seconds.')

    thr_requested = throttle(a_longitudinal_rear, x, t, v, a_rear_longitudinal_max, a_rear_cornering_max, thr, dt) # Calculate throttle before braking.

    P_raw = ((RPM * 2 * 3.14159265359 * T) / 60)  # Power in Watts
    # F = P*thr / v
    # thr = F*v / P
    
    thr_max = max(0, F_rear_long_available*v / P_raw) # Use 0 to prevent a 0 or negative F_rear_long_availabel from crashing the simulation. 
    if thr_max <= 0:
        raise ValueError('Error: Velocity must be positive.')
    thr = min(1, thr_requested, thr_max)
    P = P_raw*thr

    # Override calculated power while a shift is in progress.
    if t > shift_start_time and t <= shift_end_time:
        P = 0.0

    min_power_per_gear[Gear] = min(min_power_per_gear[Gear], P) # Update min power for the current gear if needed
    max_power_per_gear[Gear] = max(max_power_per_gear[Gear], P) # Update max power for the current gear if needed

    br_requested = braking(a_longitudinal_front, a_longitudinal_rear, x, thr, a_front_longitudinal_min, a_rear_longitudinal_min, br, dt)
    br_max = min(1.0,
                F_front_tires_max / F_front_braking,
                F_rear_tires_max / F_rear_braking)
    br = min(br_max, br_requested)
    F_front_brake = F_front_braking * br
    F_rear_brake = F_rear_braking * br
    F_brake = (F_front_braking + F_rear_braking) * br

    a_global_front_theoretical = F_front_tires_max / m
    a_global_rear_theoretical = F_rear_tires_max / m
    a_lateral_front = F_c_front / m
    a_lateral_rear = F_c_rear / m 
    a_long_car = ((P/v) - F_drag - F_rr - F_brake) / m # Requested net longitudinal acceleration (m/s^2).
    a_long_front_tires = - F_front_brake / m
    a_long_rear_tires = ((P/v) - F_rear_brake) / m

    if a_long_car >= 0:
        a_longitudinal_front = min(a_long_front_tires, a_front_longitudinal_max) # Approximate traction upper bound on net acceleration.
        a_longitudinal_rear = min(a_long_rear_tires, a_rear_longitudinal_max) # Approximate traction upper bound on net acceleration.
    if a_long_car < 0:
        a_longitudinal_front = max(a_long_front_tires, a_front_longitudinal_min) # Approximate traction upper bound on net acceleration.
        a_longitudinal_rear = max(a_long_rear_tires, a_rear_longitudinal_min) # Approximate traction upper bound on net acceleration.

    a_global_front_actual = sqrt(a_longitudinal_front**2 + a_lateral_front**2)
    Grip_limit_tolerance = 1.001 # Allow a 0.1% tolerance for grip limit exceedance due to numerical errors.
    if a_global_front_actual > a_global_front_theoretical * Grip_limit_tolerance:
        raise ValueError(f"Front grip limit exceeded at {t:.6} seconds and at {x:.6} meters")
    
    a_global_rear_actual = sqrt(a_longitudinal_rear**2 + a_lateral_rear**2)
    if a_global_rear_actual > a_global_rear_theoretical * Grip_limit_tolerance:
        raise ValueError(f"Rear grip limit exceeded at {t:.6} seconds and at {x:.6} meters. Fix it")
    
    # Calculate throttle and brake commands.
    v += a_long_car * dt # Update velocity
    if v <= 5 and a_long_car < 0: # Debug negative velocity
        v = 5 # Numerical speed reset; not a physical standstill model.

    x += v * dt # Update position
    t += dt # Update time
    a_global_front_max = max(a_global_front_max, a_global_front_actual) # Update extrema each timestep.
    a_global_rear_max = max(a_global_rear_max, a_global_rear_actual) # Update extrema each timestep.
    a_global_front_min = min(a_global_front_min, a_global_front_actual)
    a_global_rear_min = min(a_global_rear_min, a_global_rear_actual) # Update extrema each timestep.



    # Track acceleration extrema in simulate().
    return v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear, min_power_per_gear, max_power_per_gear


def simulate(dt, record=False, decimation=100): # Simulate one lap at the supplied timestep.
    # Record every decimation steps when record=True.
    if record:
        for lst in (
            velocity_data, time_data, upshift_timing_data, a_data,
            x_linear_data, Gear_data, thr_data, br_data, RPM_data,
            G_force_front_data, G_force_rear_data,
            G_force_front_limit_data, G_force_rear_limit_data,
        ):
            lst.clear()
    
    # Initialize Plot Data
    step_count = 0


    # Initialize segment snapshots to None.
    v_a = v_b = v_c = v_d = v_e = v_f = v_g = v_h = v_i = None
    a_a_long_car = a_b_long_car = a_c_long_car = a_d_long_car = a_e_long_car = a_f_long_car = a_g_long_car = a_h_long_car = a_i_long_car = None
    a_longitudinal_front = 0
    a_longitudinal_rear = 0
    t_a = t_b = t_c = t_d = t_e = t_f = t_g = t_h = t_i = None
    # Braking Zone Data
    global d_brake_a, d_brake_b, d_brake_c, d_brake_d # Modify shared braking distances; do not reset them.
    # Reuse previous-run braking distances when acceptable.
    previous_brakes = [d_brake_a, d_brake_b, d_brake_c, d_brake_d]
    dx_braking = 100 # Initialize dx it as a local variable.


    a_global_front_max = -float('inf') # Initialize acceleration extrema.
    a_global_rear_max = -float('inf')
    a_global_front_min = float('inf')
    a_global_rear_min = float('inf')


    min_power_per_gear = {Gear: float('inf') for Gear in range(1, 9)} # Initialize per-gear power minima.
    max_power_per_gear = {Gear: float('0.0') for Gear in range(1, 9)} # Initialize per-gear power maxima.


    d_low = 0 # lowest possible braking distance
    d_high = 450   # highest possible braking distance
    global v_max_cornering
    target_speed = v_max_cornering - e_entry_speed/2 # Represents midpoint of target range, v_max_cornering - e_entry_speed <= target_speed <= v_max_cornering


    def straight_1_error(d_trial): # compute error in optimized braking distance
        global d_brake_a
        nonlocal a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min
        d_brake_a = d_trial


        v = 0.1 # initial velocity in m/s
        t = 0 # initial time in seconds
        x = 0 # initial position in meters
        starting_gear = 1
        Gear = starting_gear # Start in Gear 2 for better traction
        a_long_car = 0 # initial acceleration
        a_longitudinal_front = 0
        a_longitudinal_rear = 0
        shift_start_time = 0
        shift_end_time = 0
        thr = 0
        br = 0
        v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear = compute_acceleration_segments(v, x, t, a_longitudinal_front, a_longitudinal_rear, Gear, dt, shift_start_time, shift_end_time, thr, br, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min) # Advance the trial state one timestep.


        while x <= xf_a: # From start finish line to turn 1

            if br > 0.0 and v < target_speed - 2.0:
                return v - target_speed

            v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear = compute_acceleration_segments(v, x, t, a_longitudinal_front, a_longitudinal_rear, Gear, dt, shift_start_time, shift_end_time, thr, br, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min) # Advance the trial state one timestep.


        return v - target_speed # Entry-speed error from midpoint target; band is +/- e_entry_speed/2.
        # Positive: above the midpoint target.
        # Negative: below the midpoint target.


    # Test no braking first


    error_low = straight_1_error(d_low) # Evaluate the trial braking distance.
    v_no_brake = error_low + target_speed # Recover entry speed from the midpoint error.


    if v_no_brake <= v_max_cornering: # No-brake entry speed satisfies the lateral speed limit.
        d_brake_a = 0.0
        print("Straight 1: no braking needed; solver skipped.")


    else: # Approaches the corner too fast.
        error_previous = straight_1_error(previous_brakes[0]) # Test the previous-run braking distance.
        # Evaluate the trial braking distance.
        print(f"Braket errors: "
              f"Entry Speed Delta - No Braking: {error_low:.6f} m/s, Entry Speed Delta - Previous Iteration's Solution: {error_previous:.6f} m/s")


        if -e_entry_speed/2 <= error_previous < e_entry_speed/2: # Accept the previous solution within the speed band.
            # Upper error bound corresponds to v_max_cornering.
            # Lower error bound corresponds to v_max_cornering - e_entry_speed.
            d_brake_a = previous_brakes[0] # Restore the accepted braking distance after trial evaluations.
            print('Straight 1: Solution from previous dt solution meets target.')


        else: 
            max_attempts = 5
            attempt = 1

            distance_tol = e_braking_distance # distance tolerance initialization
            for attempt in range(1, 6): # 1, 2, 3, 4, 5
                result = root_scalar(straight_1_error, 
                                        bracket=(d_low, d_high), # Brent bracket in metres.
                                        method="brentq", 
                                        xtol=distance_tol,  # Distance tolerance (m), not speed tolerance.
                                        maxiter=100,)

                attempt += 1

                d_brake_a = result.root  # Store the candidate braking distance.

                print(f"Braking Distance: {d_brake_a:.6f} m, Solver iterations: {result.iterations}, Solver function calls: {result.function_calls}") 


                if not result.converged:
                    raise RuntimeError(result.flag)

                
                error_converged = straight_1_error(d_brake_a)
                if -e_entry_speed/2 <= error_converged <= e_entry_speed/2:
                    break

                elif attempt < max_attempts: 
                    distance_tol /= 2 # Tighten the local tolerance; preserve the baseline.
                    continue

                else: 
                    raise RuntimeError("Your braking solution for Straight 1 yielded too high of a corner entry speed. Consider reducing timestep size before making other changes. ")


    # Actually run this segment with chosen braking point


    v = 0.1 # initial velocity in m/s
    t = 0 # initial time in seconds
    x = 0 # initial position in meters
    starting_gear = 1
    Gear = starting_gear # Start in Gear 2 for better traction
    a_long_car = 0 # initial acceleration
    a_longitudinal_front = 0
    a_longitudinal_rear = 0
    shift_start_time = 0
    shift_end_time = 0
    thr = 0
    br = 0



    while x <= xf_a: # From start finish line to turn 1 after converging on a braking zone

        previous_gear = Gear 

        v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear = compute_acceleration_segments(v, x, t, a_longitudinal_front, a_longitudinal_rear, Gear, dt, shift_start_time, shift_end_time, thr, br, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min) # Advance the trial state one timestep.


        min_power_per_gear[Gear] = min(min_power_per_gear[Gear], P) # Update min power for the current gear if needed
        max_power_per_gear[Gear] = max(max_power_per_gear[Gear], P) # Update max power for the current gear if needed


        # Plotting chart
        if record and step_count % decimation == 0:
            F_drag, F_front_downforce, F_rear_downforce, F_front_tires_max, F_rear_tires_max, F_c_front, F_c_rear, F_rear_long_available, a_front_longitudinal_max, a_front_longitudinal_min, a_rear_longitudinal_max, a_rear_longitudinal_min, v_max_cornering, a_front_cornering_max, a_front_cornering_min, a_rear_cornering_max, a_rear_cornering_min, c, F_rr  = compute_forces(v, x) # Refresh forces at the recorded speed.
            update_data(v, t, g, x, Gear, thr, br, RPM, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual) # Record a decimated sample.
        step_count += 1 # Runs regardless

        if record and Gear > previous_gear:
            upshift_timing_data.append(t)

         
    v_a = v # Save the segment state.
    a_a_long_car = a_long_car
    a_a_longitudinal_front = a_longitudinal_front
    a_a_longitudinal_rear = a_longitudinal_rear
    t_a = t
    shift_start_time_a = shift_start_time
    shift_end_time_a = shift_end_time
    thr_a = thr
    br_a = br
    # dx_braking = 100 # Reset dx_braking to global. Supressed bc brentq doesn't need it
    print('Car had to brake for Turn 1 for ' + str(d_brake_a) + ' meters.')
    print('Car has entered turn 1 at ' + str(t) + ' seconds and at ' + str(v) + ' m/s')


    while x > xf_a and x <= xf_b: # Turn 1 Segment

        previous_gear = Gear
        v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear, min_power_per_gear, max_power_per_gear = step_corner(min_power_per_gear, max_power_per_gear, v, a_longitudinal_front, a_longitudinal_rear, x, t, thr, br, Gear, shift_start_time, shift_end_time, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, dt)

        # Record decimated samples during lap replay.
        if record and step_count % decimation == 0:
            update_data(v, t, g, x, Gear, thr, br, RPM, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual) # Record a decimated sample.
        step_count += 1 # happens every time regardless

        if record and Gear > previous_gear:
            upshift_timing_data.append(t)

    # This column acts at the end
    v_b = v # Save the segment state.
    a_b_long_car = a_long_car
    a_b_longitudinal_front = a_longitudinal_front
    a_b_longitudinal_rear = a_longitudinal_rear
    t_b = t
    Gear_b = Gear
    x_b = x
    shift_start_time_b = shift_start_time
    shift_end_time_b = shift_end_time
    thr_b = thr
    br_b = br


    print('Car has exited turn 1 at ' + str(t) + ' seconds and at ' + str(v) + ' m/s')




    def straight_2_error(d_trial): # Compute error in optimized braking distance.
        global d_brake_b
        nonlocal a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min
        d_brake_b = d_trial


        v = v_b # Restore segment-start speed (m/s).
        t = t_b # Restore segment-start time (s).
        x = x_b # Restore segment-start position (m).
        Gear = Gear_b # Restore segment-start gear.
        a_long_car = a_b_long_car # Restore segment-start acceleration (m/s^2).
        a_longitudinal_front = a_b_longitudinal_front
        a_longitudinal_rear = a_b_longitudinal_rear
        shift_start_time = shift_start_time_b
        shift_end_time = shift_end_time_b
        thr = thr_b
        br = br_b


        while x > xf_b and x <= xf_c: # Straight 2

            if br > 0.0 and v < target_speed - 2.0:
                return v - target_speed

            v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear = compute_acceleration_segments(v, x, t, a_longitudinal_front, a_longitudinal_rear, Gear, dt, shift_start_time, shift_end_time, thr, br, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min) # Advance the trial state one timestep.


        return v - target_speed # Entry-speed error from midpoint target; band is +/- e_entry_speed/2.
        # Positive: above the midpoint target.
        # Negative: below the midpoint target.


    # Test no braking first.


    error_low = straight_2_error(d_low) # Evaluate the trial braking distance.
    v_no_brake = error_low + target_speed # Recover entry speed from the midpoint error.


    if v_no_brake <= v_max_cornering: # No-brake entry speed satisfies the lateral speed limit.
        d_brake_b = 0.0
        print("Straight 2: no braking needed; solver skipped.")

    else: # Approaches the corner too fast.
        error_previous = straight_2_error(previous_brakes[1]) # Test the previous-run braking distance.
        # Evaluate the trial braking distance.
        print(f"Braket errors: "
              f"Entry Speed Delta - No Braking: {error_low:.6f} m/s, Entry Speed Delta - Previous Iteration's Solution: {error_previous:.6f} m/s")

        if -e_entry_speed/2 <= error_previous < e_entry_speed/2: # Accept the previous solution within the speed band.
            # Upper error bound corresponds to v_max_cornering.
            # Lower error bound corresponds to v_max_cornering - e_entry_speed.
            d_brake_b = previous_brakes[1] # Restore the accepted braking distance after trial evaluations.
            print('Straight 2: Solution from previous dt solution meets target.')

        else:
            max_attempts = 5
            attempt = 1

            distance_tol = e_braking_distance # initialize distance_tol
            for attempt in range(1, 6): # 1, 2, 3, 4, 5
                result = root_scalar(straight_2_error,
                                        bracket=(d_low, d_high), # Brent bracket in metres.
                                        method="brentq",
                                        xtol=distance_tol, # Distance tolerance (m), not speed tolerance.
                                        maxiter=100,)

                attempt += 1

                d_brake_b = result.root # Store the candidate braking distance.

                print(f"Braking Distance: {d_brake_b:.6f} m, Solver iterations: {result.iterations}, Solver function calls: {result.function_calls}") 

                if not result.converged:
                    raise RuntimeError(result.flag)

                error_converged = straight_2_error(d_brake_b)
                if -e_entry_speed/2 <= error_converged <= e_entry_speed/2:
                    break

                elif attempt < max_attempts:
                    distance_tol /= 2
                    continue

                else:
                    raise RuntimeError("Your braking solution for Straight 2 yielded too high of a corner entry speed. Fix it")


    # Restore the segment start state before replay.
    v = v_b # initial velocity in m/s
    t = t_b # initial time in seconds
    x = x_b # initial position in meters
    a_long_car = a_b_long_car # initial acceleration
    a_c_longitudinal_front = a_longitudinal_front
    a_c_longitudinal_rear = a_longitudinal_rear
    Gear = Gear_b
    shift_start_time = shift_start_time_b
    shift_end_time = shift_end_time_b
    thr = thr_b
    br = br_b
    
    while x > xf_b and x <= xf_c: # Straight 2 Simulation having converged on a braking point

        previous_gear = Gear

        v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear = compute_acceleration_segments(v, x, t, a_longitudinal_front, a_longitudinal_rear, Gear, dt, shift_start_time, shift_end_time, thr, br, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min) # Advance the trial state one timestep.

        min_power_per_gear[Gear] = min(min_power_per_gear[Gear], P) # Update min power for the current gear if needed
        max_power_per_gear[Gear] = max(max_power_per_gear[Gear], P) # Update max power for the current gear if needed


            # Plotting chart Segment
        if record and step_count % decimation == 0:
            # Only runs when recording is enabled.
            update_data(v, t, g, x, Gear, thr, br, RPM, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual) # Record a decimated sample.
        step_count += 1 # Runs regardless

        if record and Gear > previous_gear:
            upshift_timing_data.append(t)



    v_c = v # Save the segment state.
    a_c_long_car = a_long_car
    a_c_longitudinal_front = a_longitudinal_front
    a_c_longitudinal_rear = a_longitudinal_rear
    t_c = t
    shift_start_time_c = shift_start_time
    shift_end_time_c = shift_end_time
    thr_c = thr
    br_c = br
    # dx_braking = 100 # Reset dx_braking. Supressed bc brentq doesn't depend on dx_braking. Only bisection does
    print('Car had to brake for Turn 2 for ' + str(d_brake_b) + ' meters.')
    print('Car has exited straight 2 at ' + str(t) + ' seconds and at ' + str(v) + ' m/s')


    while x > xf_c and x <= xf_d: # Turn 2 Settings. No braking mid-corner

        previous_gear = Gear
        v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear, min_power_per_gear, max_power_per_gear = step_corner(min_power_per_gear, max_power_per_gear, v, a_longitudinal_front, a_longitudinal_rear, x, t, thr, br, Gear, shift_start_time, shift_end_time, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, dt)

        # Data for plotting
        # Record decimated samples during lap replay.
        if record and step_count % decimation == 0:
            update_data(v, t, g, x, Gear, thr, br, RPM, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual) # Record a decimated sample.
        step_count += 1 # happens every time regardless

        if record and Gear > previous_gear:
            upshift_timing_data.append(t)

    v_d = v # Save the segment state.
    a_d_long_car = a_long_car
    a_d_longitudinal_front = a_longitudinal_front
    a_d_longitudinal_rear = a_longitudinal_rear
    t_d = t
    Gear_d = Gear
    x_d = x
    shift_start_time_d = shift_start_time
    shift_end_time_d = shift_end_time
    thr_d = thr
    br_d = br

    print('Car has exited turn 2 at ' + str(t) + ' seconds and at ' + str(v) + ' m/s')


    def straight_3_error(d_trial): # Compute error in optimized braking distance.
        global d_brake_c
        nonlocal a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min
        d_brake_c = d_trial


        v = v_d # Restore segment-start speed (m/s).
        t = t_d # Restore segment-start time (s).
        x = x_d # Restore segment-start position (m).
        Gear = Gear_d # Restore segment-start gear.
        a_long_car = a_d_long_car # Restore segment-start acceleration (m/s^2).
        a_longitudinal_front = a_d_longitudinal_front
        a_longitudinal_rear = a_d_longitudinal_rear
        shift_start_time = shift_start_time_d
        shift_end_time = shift_end_time_d
        thr = thr_d
        br = br_d

        v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear = compute_acceleration_segments(v, x, t, a_longitudinal_front, a_longitudinal_rear, Gear, dt, shift_start_time, shift_end_time, thr, br, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min) # Advance the trial state one timestep.


        while x > xf_d and x <= xf_e: # From the exit of Turn 2 to the entry of Turn 3.

            if br > 0.0 and v < target_speed - 2.0:
                return v - target_speed

            v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear = compute_acceleration_segments(v, x, t, a_longitudinal_front, a_longitudinal_rear, Gear, dt, shift_start_time, shift_end_time, thr, br, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min) # Advance the trial state one timestep.



        return v - target_speed # Entry-speed error from midpoint target; band is +/- e_entry_speed/2.
        # Positive: above the midpoint target.
        # Negative: below the midpoint target.


    # Test no braking first.


    error_low = straight_3_error(d_low) # Evaluate the trial braking distance.
    v_no_brake = error_low + target_speed # Recover entry speed from the midpoint error.


    if v_no_brake <= v_max_cornering: # No-brake entry speed satisfies the lateral speed limit.
        d_brake_c = 0.0
        print("Straight 3: no braking needed; solver skipped.")

    else: # Approaches the corner too fast.
        error_previous = straight_3_error(previous_brakes[2]) # Test the previous-run braking distance.
        # Evaluate the trial braking distance.
        print(f"Braket errors: "
              f"Entry Speed Delta - No Braking: {error_low:.6f} m/s, Entry Speed Delta - Previous Iteration's Solution: {error_previous:.6f} m/s")

        if -e_entry_speed/2 <= error_previous < e_entry_speed/2: # Accept the previous solution within the speed band.
            # Upper error bound corresponds to v_max_cornering.
            # Lower error bound corresponds to v_max_cornering - e_entry_speed.
            d_brake_c = previous_brakes[2] # Restore the accepted braking distance after trial evaluations.
            print('Straight 3: Solution from previous dt solution meets target.')

        else:
            max_attempts = 5
            attempt = 1

            distance_tol = e_braking_distance
            for attempt in range(1, 6): # 1, 2, 3, 4, 5
                result = root_scalar(straight_3_error,
                                        bracket=(d_low, d_high), # Brent bracket in metres.
                                        method="brentq",
                                        xtol=distance_tol, # Distance tolerance (m), not speed tolerance.
                                        maxiter=100,)

                attempt += 1

                d_brake_c = result.root # Store the candidate braking distance.

                print(f"Braking Distance: {d_brake_c:.6f} m, Solver iterations: {result.iterations}, Solver function calls: {result.function_calls}") 

                if not result.converged:
                    raise RuntimeError(result.flag)

                error_converged = straight_3_error(d_brake_c)
                if -e_entry_speed/2 <= error_converged <= e_entry_speed/2:
                    break

                elif attempt < max_attempts:
                    distance_tol /= 2
                    continue

                else:
                    raise RuntimeError("Your braking solution for Straight 3 yielded too high of a corner entry speed. Fix it")

    # Restore the segment start state before replay.
    v = v_d # initial velocity in m/s
    t = t_d # initial time in seconds
    x = x_d # initial position in meters
    a_long_car = a_d_long_car # initial acceleration
    a_longitudinal_front = a_d_longitudinal_front
    a_longitudinal_rear = a_d_longitudinal_rear
    Gear = Gear_d
    shift_start_time = shift_start_time_d
    shift_end_time = shift_end_time_d
    thr = thr_d
    br = br_d

    while x > xf_d and x <= xf_e: # Straight 3 Simulation after converging on a braking point


        previous_gear = Gear
        v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear = compute_acceleration_segments(v, x, t, a_longitudinal_front, a_longitudinal_rear, Gear, dt, shift_start_time, shift_end_time, thr, br, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min) # Advance the trial state one timestep.

        min_power_per_gear[Gear] = min(min_power_per_gear[Gear], P) # Update min power for the current gear if needed
        max_power_per_gear[Gear] = max(max_power_per_gear[Gear], P) # Update max power for the current gear if needed

            # Plotting chart Segment
        if record and step_count % decimation == 0:
            # Only runs when recording is enabled.
            update_data(v, t, g, x, Gear, thr, br, RPM, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual) # Record a decimated sample.
        step_count += 1 # Runs regardless


        if record and Gear > previous_gear:
            upshift_timing_data.append(t)


    v_e = v # Save the segment state.
    a_e_long_car = a_long_car
    a_e_longitudinal_front = a_longitudinal_front
    a_e_longitudinal_rear = a_longitudinal_rear
    t_e = t
    thr_e = thr
    br_e = br
    print('Car had to brake for Turn 3 for ' + str(d_brake_c) + ' meters.')
    print('Car has exited straight 3 at ' + str(t) + ' seconds and at ' + str(v) + ' m/s')


    while x > xf_e and x <= xf_f: # Turn 3 Settings. No braking mid-corner

        previous_gear = Gear

        v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear, min_power_per_gear, max_power_per_gear = step_corner(min_power_per_gear, max_power_per_gear, v, a_longitudinal_front, a_longitudinal_rear, x, t, thr, br, Gear, shift_start_time, shift_end_time, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, dt)


        # Record decimated samples during lap replay.
        if record and step_count % decimation == 0:
            update_data(v, t, g, x, Gear, thr, br, RPM, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual) # Record a decimated sample.
        step_count += 1 # happens every time regardless

        if record and Gear > previous_gear:
            upshift_timing_data.append(t)

    v_f = v # Save the segment state.
    a_f_long_car = a_long_car
    a_f_longitudinal_front = a_longitudinal_front
    a_f_longitudinal_rear = a_longitudinal_rear
    t_f = t
    x_f = x
    Gear_f = Gear
    shift_start_time_f = shift_start_time
    shift_end_time_f = shift_end_time
    thr_f = thr
    br_f = br

    dx_braking = 100 # Reset dx_braking
    print('Car has exited turn 3 at ' + str(t) + ' seconds and at ' + str(v) + ' m/s')


    def straight_4_error(d_trial): # Compute error in optimized braking distance.
        global d_brake_d
        nonlocal a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min
        d_brake_d = d_trial


        v = v_f # Restore segment-start speed (m/s).
        t = t_f # Restore segment-start time (s).
        x = x_f # Restore segment-start position (m).
        Gear = Gear_f # Restore segment-start gear.
        a_long_car = a_f_long_car # Restore segment-start acceleration (m/s^2).
        a_longitudinal_front = a_f_longitudinal_front
        a_longitudinal_rear = a_f_longitudinal_rear
        shift_start_time = shift_start_time_f
        shift_end_time = shift_end_time_f
        thr = thr_f
        br = br_f

        v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear = compute_acceleration_segments(v, x, t, a_longitudinal_front, a_longitudinal_rear, Gear, dt, shift_start_time, shift_end_time, thr, br, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min) # Advance the trial state one timestep.


        while x > xf_f and x <= xf_g: # From the exit of Turn 3 to the entry of Turn 4.

            if br > 0.0 and v < target_speed - 2.0:
                return v - target_speed

            v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear = compute_acceleration_segments(v, x, t, a_longitudinal_front, a_longitudinal_rear, Gear, dt, shift_start_time, shift_end_time, thr, br, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min) # Advance the trial state one timestep.


        return v - target_speed # Entry-speed error from midpoint target; band is +/- e_entry_speed/2.
        # Positive: above the midpoint target.
        # Negative: below the midpoint target.


    # Test no braking first.


    error_low = straight_4_error(d_low) # Evaluate the trial braking distance.
    v_no_brake = error_low + target_speed # Recover entry speed from the midpoint error.


    if v_no_brake <= v_max_cornering: # No-brake entry speed satisfies the lateral speed limit.
        d_brake_d = 0.0
        print("Straight 4: no braking needed; solver skipped.")

    else: # Approaches the corner too fast.
        error_previous = straight_4_error(previous_brakes[3]) # Test the previous-run braking distance.
        # Evaluate the trial braking distance.
        print(f"Braket errors: "
              f"Entry Speed Delta - No Braking: {error_low:.6f} m/s, Entry Speed Delta - Previous Iteration's Solution: {error_previous:.6f} m/s")

        if -e_entry_speed/2 <= error_previous < e_entry_speed/2: # Accept the previous solution within the speed band.
            # Upper error bound corresponds to v_max_cornering.
            # Lower error bound corresponds to v_max_cornering - e_entry_speed.
            d_brake_d = previous_brakes[3] # Restore the accepted braking distance after trial evaluations.
            print('Straight 4: Solution from previous dt solution meets target.')

        else:
            max_attempts = 5
            attempt = 1

            distance_tol = e_braking_distance # initializes the brake distance tolerance
            for attempt in range(1, 6): # 1, 2, 3, 4, 5
                result = root_scalar(straight_4_error,
                                        bracket=(d_low, d_high), # Brent bracket in metres.
                                        method="brentq",
                                        xtol=distance_tol, # Distance tolerance (m), not speed tolerance.
                                        maxiter=100,)

                attempt += 1

                d_brake_d = result.root # Store the candidate braking distance.

                print(f"Braking Distance: {d_brake_d:.6f} m, Solver iterations: {result.iterations}, Solver function calls: {result.function_calls}") 

                if not result.converged:
                    raise RuntimeError(result.flag)

                error_converged = straight_4_error(d_brake_d)
                if -e_entry_speed/2 <= error_converged <= e_entry_speed/2:
                    break

                elif attempt < max_attempts:
                    distance_tol /= 2
                    continue

                else:
                    raise RuntimeError("Your braking solution for Straight 4yielded too high of a corner entry speed. Fix it")
                    
    while x > xf_f and x <= xf_g: # Straight 4 Simulation after converging on a braking zone

        previous_gear = Gear 
        v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear = compute_acceleration_segments(v, x, t, a_longitudinal_front, a_longitudinal_rear, Gear, dt, shift_start_time, shift_end_time, thr, br, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min) # Advance the trial state one timestep.

        min_power_per_gear[Gear] = min(min_power_per_gear[Gear], P) # Update min power for the current gear if needed
        max_power_per_gear[Gear] = max(max_power_per_gear[Gear], P) # Update max power for the current gear if needed

            # Plotting chart Segment
        if record and step_count % decimation == 0: 
            # Only runs when recording is enabled.
            update_data(v, t, g, x, Gear, thr, br, RPM, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual) # Record a decimated sample.
        step_count += 1 # Runs regardless

        if record and Gear > previous_gear:
            upshift_timing_data.append(t)






    v_g = v # Save the segment state.
    a_g_long_car = a_long_car
    a_g_longitudinal_front = a_longitudinal_front
    a_g_longitudinal_rear = a_longitudinal_rear
    t_g = t
    shift_start_time_g = shift_start_time
    shift_end_time_g = shift_end_time
    thr_g = thr
    br_g = br

    print('Car had to brake for Turn 4 for ' + str(d_brake_d) + ' meters.')
    print('Car has exited straight 4 at ' + str(t) + ' seconds and at ' + str(v) + 'm/s')


    while x > xf_g and x <= xf_h: # Turn 4 Settings

        previous_gear = Gear
        v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear, min_power_per_gear, max_power_per_gear = step_corner(min_power_per_gear, max_power_per_gear, v, a_longitudinal_front, a_longitudinal_rear, x, t, thr, br, Gear, shift_start_time, shift_end_time, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, dt)


        # Record decimated samples during lap replay.
        if record and step_count % decimation == 0:
            update_data(v, t, g, x, Gear, thr, br, RPM, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual) # Record a decimated sample.
        step_count += 1 # happens every time regardless

        if record and Gear > previous_gear:
            upshift_timing_data.append(t)

    v_h = v # Save the segment state.
    a_h_long_car = a_long_car
    a_h_longitudinal_front = a_longitudinal_front
    a_h_longitudinal_rear = a_longitudinal_rear
    t_h = t
    shift_start_time_h = shift_start_time
    shift_end_time_h = shift_end_time
    thr_h = thr
    br_h = br

    print('Car has exited turn 4 at ' + str(t) + ' seconds and at ' + str(v) + 'm/s')


    while x > xf_h and x <= xf_i: # Straight 1 (Second half) settings


        previous_gear = Gear 
        v, t, x, Gear, P, shift_start_time, shift_end_time, thr, br, RPM, a_long_car, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual, a_longitudinal_front, a_longitudinal_rear = compute_acceleration_segments(v, x, t, a_longitudinal_front, a_longitudinal_rear, Gear, dt, shift_start_time, shift_end_time, thr, br, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min) # Advance the trial state one timestep.

        min_power_per_gear[Gear] = min(min_power_per_gear[Gear], P) # Update min power for the current gear if needed
        max_power_per_gear[Gear] = max(max_power_per_gear[Gear], P) # Update max power for the current gear if needed


            # Plotting chart Segment
        if record and step_count % decimation == 0: 
            # Only runs when recording is enabled.
            update_data(v, t, g, x, Gear, thr, br, RPM, a_global_front_theoretical, a_global_rear_theoretical, a_global_front_actual, a_global_rear_actual) # Record a decimated sample.
        step_count += 1 # Runs regardless

        if record and Gear > previous_gear:
            upshift_timing_data.append(t)

    v_i = v
    a_i_long_car = a_long_car
    a_i_longitudinal_front = a_longitudinal_front
    a_i_longitudinal_rear = a_longitudinal_rear
    t_i = t
    shift_start_time_i = shift_start_time
    shift_end_time_i = shift_end_time
    thr_i = thr
    br_i = br

    dx_braking = 100 # Reset dx_braking
    print('Car has reached start/finish line at at ' + str(t) + ' seconds and at ' + str(v) + 'm/s')
    
    # Return from simulate() after the lap.


    return t, a_long_car, v, Gear, max_power_per_gear, min_power_per_gear, v_a, v_b, v_c, v_d, v_e, v_f, v_g, v_h, v_i, a_a_long_car, a_b_long_car, a_c_long_car, a_d_long_car, a_e_long_car, a_f_long_car, a_g_long_car, a_h_long_car, a_i_long_car, t_a, t_b, t_c, t_d, t_e, t_f, t_g, t_h, t_i, a_global_front_max, a_global_rear_max, a_global_front_min, a_global_rear_min, d_brake_a, d_brake_b, d_brake_c, d_brake_d, velocity_data, time_data, upshift_timing_data, a_data, x_linear_data, Gear_data, thr_data, br_data, G_force_front_data, G_force_rear_data, G_force_front_limit_data, G_force_rear_limit_data, RPM_data # Return lap results and recorded data.

# Convergence Loop
t1, a_long_car1, v1, Gear1, max_power_per_gear1, min_power_per_gear1, v_a1, v_b1, v_c1, v_d1, v_e1, v_f1, v_g1, v_h1, v_i1, a_a_long_car1, a_b_long_car1, a_c_long_car1, a_d_long_car1, a_e_long_car1, a_f_long_car1, a_g_long_car1, a_h_long_car1, a_i_long_car1, t_a1, t_b1, t_c1, t_d1, t_e1, t_f1, t_g1, t_h1, t_i1, a_global_front_max1, a_global_rear_max1, a_global_front_min1, a_global_rear_min1, d_brake_a1, d_brake_b1, d_brake_c1, d_brake_d1, velocity_data1, time_data1, upshift_timing_data1, a_data1, x_linear_data1, Gear_data1, thr_data_1, br_data1, G_force_front_data1, G_force_rear_data1, G_force_front_limit_data1, G_force_rear_limit_data1, RPM_data1 = simulate(dt, record=False) # Run the timestep and unpack its returned results.N = 0
N = 0

while True: # runs until break
    dt = dt / 2 # Half timestep size
    N += 1

    t2, a_long_car2, v2, Gear2, max_power_per_gear2, min_power_per_gear2, v_a2, v_b2, v_c2, v_d2, v_e2, v_f2, v_g2, v_h2, v_i2, a_a_long_car2, a_b_long_car2, a_c_long_car2, a_d_long_car2, a_e_long_car2, a_f_long_car2, a_g_long_car2, a_h_long_car2, a_i_long_car2, t_a2, t_b2, t_c2, t_d2, t_e2, t_f2, t_g2, t_h2, t_i2, a_global_front_max2, a_global_rear_max2, a_global_front_min2, a_global_rear_min2, d_brake_a2, d_brake_b2, d_brake_c2, d_brake_d2, velocity_data2, time_data2, upshift_timing_data2, a_data2, x_linear_data2, Gear_data2, thr_data2, br_data2, G_force_front_data2, G_force_rear_data2, G_force_front_limit_data2, G_force_rear_limit_data2, RPM_data2 = simulate(dt, record=True) # Run the timestep and unpack its returned results.    
    if abs(t2 - t1) < e: # Check lap-time convergence only.
        print('Your starting timestep size of ' + str(2**N * dt) + ' s achieved your desired error of ' + str(e) + ' s after ' + str(N) + ' refinement loops. Maybe you can reduce computational cost by increasing timestep size. ')
        print('Solver converged in ' + str(N) + ' refinement loops.')
        break
    else:
        print('A timestep size of ', dt, ' did not achieve the desired error of 1e-3 s.')
        t1, v1, a_long_car1 = t2, v2, a_long_car2 # Retain the latest results for the next comparison.
        continue






RPM_data_points = print("According to RPM_data, a total of  " + str(len(RPM_data)) + " were recorded. ")
N_upshifts = print("According to upshift_timing_data, the car upshifted a total of " + str(len(upshift_timing_data)) + " times")
V_max_cornering = print('For reference, the max cornering speed was ' + str(v_max_cornering) + 'm/s')
Gf = print('The car finished in gear: ' + str(Gear2)) # Print final gear.
tf = print('Lap was completed in: ' + str(t_i2) + ' s') # Prints final time in seconds
af = print('Final longitudinal Acceleration was: ' + str(a_i_long_car2) + ' m/s^2') # Prints final acceleration in m/s^2
G_force_front_max = print("Max reported front G-force is " + str(a_global_front_max2 / g) + " G's ") # Print maximum longitudinal acceleration in g.
G_force_rear_max = print("Max reported rear G-force is " + str(a_global_rear_max2 / g) + " G's ") # Print maximum longitudinal acceleration in g.
G_force_front_min = print("Min reported front G-force is " + str(a_global_front_min2 / g) + " G's ") # Print maximum longitudinal acceleration in g.
G_force_rear_min = print("Min reported rear G-force is " + str(a_global_rear_min2 / g) + " G's ") # Print maximum longitudinal acceleration in g.
vf = print('Final Velocity was ' + str(v_i2) + ' m/s') # Prints final velocity in m/s
vf_mph = v_i2 * 2.23694 # Converts final velocity to miles per hour
vf_mph = print('vf in mph = ' + str(vf_mph) + ' mph')
dt_f = print(f'Converged timestep size: {dt:.6f} s')
x_braking1 = print('The braking distance for Turn 1 was ' + str(d_brake_a2) + ' meters.')
x_braking2 = print('The braking distance for Turn 2 was ' + str(d_brake_b2) + ' meters.')
x_braking3 = print('The braking distance for Turn 3 was ' + str(d_brake_c2) + ' meters.')
x_braking4 = print('The braking distance for Turn 4 was ' + str(d_brake_d2) + ' meters.')


# Display min and max RPM Results based on your equations,


for gear in range(1, 9): # Gears 1-8
    v_min, v_max = gear_ranges[gear] # we defined gear max to be 500


    if gear == 8: # Use saved segment speeds to bound the eighth-gear RPM scan.
        v_max = max(v_a2, v_b2, v_c2, v_d2, v_e2, v_f2, v_g2, v_h2, v_i2) # max(a, b) chooses the largest between a and b.
   
    RPM_List = [Power(v, gear) for v in range(int(v_min), int(v_max) + 1)]
    RPM_min = min(RPM_List)
    RPM_max = max(RPM_List)
    print('The min RPM in Gear ' + str(gear) + ' is '+ str(RPM_min) + ' RPM.', end='. ') # Prints min RPM in each gear
    print('The max RPM in Gear ' + str(gear) + ' is '+ str(RPM_max) + ' RPM.') # Prints max RPM in each gear


# Display min and max power output in each gear in kW and HP
for gear in range(1, 9): # Gears 1-8
    # print('The min power output in Gear ' + str(gear) + ' is '+ str(0.001 * min_power_per_gear2[gear]) + ' kW') # Prints min power output in each gear
    # print('The max power output in Gear ' + str(gear) + ' is '+ str(0.001 * max_power_per_gear2[gear]) + ' kW') # Prints max power output in each gear
    print('The min power output in Gear ' + str(gear) + ' is '+ str(0.00134102 * min_power_per_gear2[gear]) + ' HP', end='. ') # Prints min power output in each gear
    print('The max power output in Gear ' + str(gear) + ' is '+ str(0.00134102 * max_power_per_gear2[gear]) + ' HP') # Prints max power output in each gear


def telemetry(time_data, thr_data, RPM_data, G_force_front_data, G_force_rear_data, G_force_front_limit_data, G_force_rear_limit_data, velocity_data, upshift_timing_data, Gear_data):
    thr_data_percentage = 100*np.asarray(thr_data)
    velocity_kph_data = 3.6*np.asarray(velocity_data) 
    upshift_array = np.asarray(upshift_timing_data)
    time_array = np.asarray(time_data)
    G_force_front_array = np.asarray(G_force_front_data)
    G_force_rear_array = np.asarray(G_force_rear_data)
    G_force_front_limit_array = np.asarray(G_force_front_limit_data)
    G_force_rear_limit_array = np.asarray(G_force_rear_limit_data)

    Gear_array = np.asarray(Gear_data)


    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(8, 8)) # 2 rows, 2 columns

    ax1.plot(time_data, thr_data_percentage)
    # a_grip_max = a_rear_grip_limit (no losses)
    # throttle is computed by max grip available, then a is computed taking into consideration rolling resistance, drag, 
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Throttle Position (%)')
    ax1.set_title('Throttle vs Time')
    t_end = 8
    shifts_in_view = upshift_array[upshift_array < t_end]
    ax1.set_xlim(0, t_end)
    ax1.set_ylim(-5, 105)
    for time_of_shift in shifts_in_view: # 
        index = np.searchsorted(time_array, time_of_shift)    # finds out what timestep after a given time_of_shift happened
        index = min(index, len(Gear_array) - 1)  # Chose between that timestep or the second to last timestep, assuming Gear_data and time_data are same length which they are 
        new_gear = Gear_array[index] # Choose X entry in Gear_data as the Gear
        ax1.axvline(x=time_of_shift, color="red", linestyle="--", label=f"Upshift to Gear {new_gear}")
    ax1.axhline(y=0, color="red", linestyle="--", linewidth=1, label="No Throttle")
    ax1.axhline(y=100, color="red", linestyle="--", linewidth=1, label="Full Throttle")
    ax1.legend()


    ax2.plot(time_data, RPM_data)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('RPM')
    ax2.set_title('RPM vs Time')
    t_end = 8
    ax2.set_xlim(0, t_end)
    ax2.set_ylim(0, 13000)
    for time_of_shift in shifts_in_view: # 
        index = np.searchsorted(time_array, time_of_shift)    # finds out what timestep after a given time_of_shift happened
        index = min(index, len(Gear_array) - 1)  # Chose between that timestep or the second to last timestep, assuming Gear_data and time_data are same length which they are 
        new_gear = Gear_array[index] # Choose X entry in Gear_data as the Gear
        ax2.axvline(x=time_of_shift, color="red", linestyle="--", label=f"Upshift to Gear {new_gear}")
    ax2.legend()

    ax3.plot(time_data, G_force_front_limit_array, color="Black", label="Max Theoretical Front G-force (G's)", zorder=1) 
    ax3.plot(time_data, G_force_rear_limit_array, color="Green", label="Max Theoretical Rear G-force (G's)", zorder=1) 
    ax3.plot(time_data, G_force_front_array, color="Red", label="Actual Front G-force (G's)", zorder=2) 
    ax3.plot(time_data, G_force_rear_array, color="Purple", label="Actual Rear G-force (G's)", zorder=2) 
    # in corners, a_grip_limit converges to 0 once v = v_max_cornering
    # in straights, a_grip_limit diverges to infinity, finite power and increasing drag ensure a < a_grip_limit
    ax3.axhline(y=0, color="red", linestyle="--", label="0 G's")
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel("Acceleration Grip Limit (G's)")
    ax3.set_title('Grip Limit vs Time')
    ax3.set_xlim(time_data[0], time_data[-1])
    ax3.legend()

    ax4.plot(time_data, velocity_kph_data, color="Black", label="Velocity (kph)")
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Velocity (kph)')
    ax4.set_title('Velocity vs Time')
    ax4.set_xlim(time_data[0], time_data[-1])
    ax4.set_ylim( min(velocity_kph_data), 1.1* max(velocity_kph_data) )
    ax4.legend()


    fig.tight_layout(h_pad=1.0)
    fig.tight_layout(w_pad=1.0)
    plt.show()
    return fig, ax1, ax2, ax3, ax4
telemetry = telemetry(time_data, thr_data, RPM_data, G_force_front_data, G_force_rear_data, G_force_front_limit_data, G_force_rear_limit_data, velocity_data, upshift_timing_data, Gear_data)



def plot_track(x_linear_data):

    # Step 1: Generate track centerline
    track_lap_length = 6*L + 2*pi*r_centerline
    track_distances = np.linspace(0, track_lap_length, 10000) # 4000 coordinates around the whole track
    track_coordinates = np.asarray( stationary_track_to_cartesian(track_distances), dtype=float )

    
    print("Number of track points:", len(track_coordinates))
    print("First track point:", track_coordinates[0])
    print("Last track point:", track_coordinates[-1])

    # Confirm the lap is complete before making closure exact.
    endpoint_gap = np.linalg.norm(
        track_coordinates[-1] - track_coordinates[0] )

    if endpoint_gap > 1e-6:
        raise ValueError(
            f"Stationary track has an endpoint gap of {endpoint_gap} m." )

    track_coordinates[-1] = track_coordinates[0]


    track_area = build_track_area(track_coordinates, total_track_width)

    
    # Step 2: Create a stationary cr st the start
    car = build_car_polygon(track_width/2, 0, pi/2, wheelbase, car_width)

    # Step 3: Generate racing line 
    car_position = np.asarray( (car_trajectory_to_cartesian(x_linear_data)), dtype=float)
    X_car_position = car_position[:, 0] # all x values
    Y_car_position = car_position[:, 1] # all y values

    # Step 4: Normal plotting
    fig, ax = plt.subplots(figsize=(8, 8))

    outer_x, outer_y = track_area.exterior.xy
    ax.plot(outer_x, outer_y, color='black', linewidth=1, label="Outer Track Wall", zorder=1)

    if len(track_area.interiors) != 1:
        raise ValueError("Expected exactly one inner track boundary.")

    inner_x, inner_y = track_area.interiors[0].xy
    ax.plot(inner_x, inner_y, color="black", linewidth=1, label="Inner Track Wall", zorder=1)


    # Plot racing line
    ax.plot(X_car_position, Y_car_position, color="orange", linewidth=1, label="Car's Trajectory", zorder=2)

    # Plot start/finish line
    ax.plot([total_track_width/2, -total_track_width/2], [0, 0], color="green", label="Start/Finish Line", zorder=2)

    # Plot starting car rectangle
    car_x, car_y = car.exterior.xy
    ax.fill(car_x, car_y, facecolor="red", edgecolor="blue", label="Starting car", zorder=3)

    ax.set_aspect('equal', adjustable="box")
    ax.set_xlabel('X Distance from Origin (m)')
    ax.set_ylabel('Y Distance from Origin (m)')
    ax.set_title('2025 F1 car Vehicle x Position Graph')
    ax.legend()

    check_car_collision(track_area, car)

    plt.tight_layout()
    plt.show()

    

    return fig, ax


track_plot = plot_track(x_linear_data)

def car_heading(distance):
    segment_distances = [0, xf_a, xf_b, xf_c, xf_d, xf_e, xf_f, xf_g, xf_h, xf_i]

    segment_headings = [pi/2, pi/2, pi, pi, 3*pi/2, 3*pi/2, 2*pi, 2*pi, 5*pi/2, 5*pi/2]

    return np.interp(distance, segment_distances, segment_headings)

def animate_car(x_linear_data, time_data, velocity_data, Gear_data, playback_speed = 1.0):

    velocity_kph_data = [3.6 * v for v in velocity_data]
    if len(x_linear_data) != len(time_data):
        raise ValueError("x_linear_data and time_data must have same number of data points.")
    
    if not np.all(np.diff(time_data) > 0):
        raise ValueError(
        "time_data must be strictly increasing. "
        "Check for duplicate samples or data from multiple simulation runs."
        )

    # Copy from plotting code
    track_lap_length = 6*L + 2*pi*r_centerline
    track_distances = np.linspace(0, track_lap_length, 10000) # 4000 coordinates around the whole track
    track_coordinates = np.asarray( stationary_track_to_cartesian(track_distances), dtype=float )
    
    print("Number of track points:", len(track_coordinates))
    print("First track point:", track_coordinates[0])
    print("Last track point:", track_coordinates[-1])

    # Confirm the lap is complete before making closure exact.
    endpoint_gap = np.linalg.norm(
        track_coordinates[-1] - track_coordinates[0] )

    if endpoint_gap > 1e-6:
        raise ValueError(
            f"Stationary track has an endpoint gap of {endpoint_gap} m." )

    track_coordinates[-1] = track_coordinates[0]


    track_area = build_track_area(track_coordinates, total_track_width)


    # Step 3: Generate racing line 
    car_position = np.asarray( (car_trajectory_to_cartesian(x_linear_data)), dtype=float)
    X_car_position = car_position[:, 0] # all x values
    Y_car_position = car_position[:, 1] # all y values

    # Step 4: Normal plotting
    fig, ax = plt.subplots(figsize=(8, 8))

    outer_x, outer_y = track_area.exterior.xy
    ax.plot(outer_x, outer_y, color='black', linewidth=1, label="Outer Track Wall", zorder=1)

    if len(track_area.interiors) != 1:
        raise ValueError("Expected exactly one inner track boundary.")

    inner_x, inner_y = track_area.interiors[0].xy
    ax.plot(inner_x, inner_y, color="black", linewidth=1, label="Inner Track Wall", zorder=1)

    # Plot start/finish line
    ax.plot([total_track_width/2, -total_track_width/2], [0, 0], color="green", label="Start/Finish Line", zorder=2)

    # Plot racing line
    ax.plot(X_car_position, Y_car_position, color="orange", linewidth=1, label="Racing Line", zorder=2)

    # Plot starting car rectangle

    initial_distance = x_linear_data[0]
    initial_X, initial_Y = car_position[0]
    initial_heading = car_heading(initial_distance)

    initial_car = build_car_polygon(initial_X, initial_Y, initial_heading, wheelbase, car_width)

    car_x, car_y = initial_car.exterior.xy

    car_artists, = ax.fill(car_x, car_y, facecolor="red", edgecolor="Blue", label="car", zorder=3)

    time_text = ax.text(0.2, 0.90, "", transform=ax.transAxes)

    vel_text = ax.text(0.2, 0.85, "", transform=ax.transAxes)

    Gear_text = ax.text(0.2, 0.80, "", transform=ax.transAxes)


    ax.set_aspect('equal', adjustable="box")
    ax.set_xlabel('X Distance from Origin (m)')
    ax.set_ylabel('Y Distance from Origin (m)')
    ax.set_title('2025 F1 car Vehicle x Position Graph')
    plt.tight_layout()
    ax.legend()


    start = None

    def init():
        nonlocal start
        start = None

        car_artists.set_xy( np.asarray(initial_car.exterior.coords) )

        car_artists.set_facecolor("red")

        time_text.set_text(f"Time: {time_data[0]:.2f} s")

        vel_text.set_text(f"Velocity: {velocity_kph_data[0]:.2f} kph")

        Gear_text.set_text(f"Gear: {Gear_data[0]}")

        return car_artists, time_text, vel_text, Gear_text


    
    def update(frame):
        nonlocal start

        if start is None:
            start = perf_counter()

        elapsed = perf_counter() - start

        lap_duration = time_data[-1] - time_data[0]
        simulation_time = time_data[0] + (playback_speed * elapsed) % lap_duration


        current_velocity_kph = np.interp(simulation_time, time_data, velocity_kph_data)

        # Latest recorded gear at or before this animation time.
        gear_index = np.searchsorted(time_data, simulation_time,side="right") - 1

        gear_index = max(0, min(gear_index, len(Gear_data) - 1))
        current_gear = Gear_data[gear_index]

        # Update displayed values.
        time_text.set_text(f"Time: {simulation_time:.2f} s")
        vel_text.set_text(f"Velocity: {current_velocity_kph:.2f} kph")
        Gear_text.set_text(f"Gear: {current_gear}")

        current_distance = np.interp(simulation_time, time_data, x_linear_data)

        X, Y = car_trajectory_to_cartesian([current_distance])[0]
        heading = car_heading(current_distance)

        current_car = build_car_polygon(X, Y, heading, wheelbase, car_width)

        car_artists.set_xy( np.asarray(current_car.exterior.coords) )

        if not track_area.contains_properly(current_car):
            car_artists.set_facecolor("magenta")
            time_text.set_text(f"Track contact/violation at t={simulation_time:.2f} s")
        else:
            car_artists.set_facecolor("red")

        return car_artists, time_text, vel_text, Gear_text

    ani = animation.FuncAnimation(fig, update, frames=None, init_func=init, interval=1000/60, blit=True, repeat=True)    

    return fig, ax, ani

animation_fig, animation_ax, car_animation = animate_car(x_linear_data, time_data, velocity_data, Gear_data, playback_speed = 1.0)

plt.show()