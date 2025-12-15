import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from typing import Callable, Dict, List
from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route('/api/plot', methods=['POST'])
def create_differential_equations(f_funcs: Dict[int, Callable], R_funcs: Dict[int, Callable]):
    
    def system(t, K):
        dKdt = np.zeros(15)
        
        R = {}
        for i in range(1, 5):
            if i in R_funcs:
                R[i] = R_funcs[i](t)
            else:
                R[i] = 0  # значение по умолчанию
        
        # Уравнение 1: dK1/dt
        dKdt[0] = -(f_funcs.get(1, lambda x: 1)(K[9]) *  # K10
                    f_funcs.get(2, lambda x: 1)(K[10]) *  # K11
                    f_funcs.get(3, lambda x: 1)(K[13]))   # K14
        
        # Уравнение 2: dK2/dt
        dKdt[1] = (f_funcs.get(4, lambda x: 1)(K[2]) *    # K3
                   f_funcs.get(5, lambda x: 1)(K[6]) *    # K7
                   f_funcs.get(6, lambda x: 1)(K[7]) *    # K8
                   f_funcs.get(7, lambda x: 1)(K[8]) *    # K9
                   f_funcs.get(8, lambda x: 1)(K[12])) -  # K13
                   (f_funcs.get(9, lambda x: 1)(K[9]) *   # K10
                    f_funcs.get(10, lambda x: 1)(K[10]) * # K11
                    f_funcs.get(11, lambda x: 1)(K[13]) * # K14
                    f_funcs.get(12, lambda x: 1)(K[14]) * # K15
                    (R[1] + R[2] + R[3] + R[4]))
        
        # Уравнение 3: dK3/dt
        dKdt[2] = f_funcs.get(13, lambda x: 1)(K[0]) - (  # K1
                    f_funcs.get(14, lambda x: 1)(K[14]) * # K15
                    (R[1] + R[3] + R[4]))
        
        # Уравнение 4: dK4/dt
        dKdt[3] = f_funcs.get(15, lambda x: 1)(K[0])      # K1
        
        # Уравнение 5: dK5/dt
        dKdt[4] = (f_funcs.get(16, lambda x: 1)(K[0]) *   # K1
                   R[2]) - R[1]
        
        # Уравнение 6: dK6/dt
        dKdt[5] = R[2] - (f_funcs.get(17, lambda x: 1)(K[3]) *   # K4
                          f_funcs.get(18, lambda x: 1)(K[10]) *  # K11
                          f_funcs.get(19, lambda x: 1)(K[11]) *  # K12
                          f_funcs.get(20, lambda x: 1)(K[13]) *  # K14
                          R[1])
        
        # Уравнение 7: dK7/dt
        dKdt[6] = (f_funcs.get(21, lambda x: 1)(K[4]) *   # K5
                   f_funcs.get(22, lambda x: 1)(K[5]) *   # K6
                   f_funcs.get(23, lambda x: 1)(K[12]) *  # K13
                   f_funcs.get(24, lambda x: 1)(K[14]) *  # K15
                   (R[1] + R[2] + R[3]))
        
        # Уравнение 8: dK8/dt
        dKdt[7] = (f_funcs.get(25, lambda x: 1)(K[4]) *   # K5
                   f_funcs.get(26, lambda x: 1)(K[5]) *   # K6
                   f_funcs.get(27, lambda x: 1)(K[10]) *  # K11
                   f_funcs.get(28, lambda x: 1)(K[12]) *  # K13
                   f_funcs.get(29, lambda x: 1)(K[13]) *  # K14
                   f_funcs.get(30, lambda x: 1)(K[14]) *  # K15
                   (R[1] + R[2] + R[3]))
        
        # Уравнение 9: dK9/dt
        dKdt[8] = (f_funcs.get(31, lambda x: 1)(K[2]) *   # K3
                   f_funcs.get(32, lambda x: 1)(K[12]) *  # K13
                   R[2]) - (f_funcs.get(33, lambda x: 1)(K[9]) *   # K10
                           f_funcs.get(34, lambda x: 1)(K[10]) *   # K11
                           f_funcs.get(35, lambda x: 1)(K[13]) *   # K14
                           R[1])
        
        # Уравнение 10: dK10/dt
        dKdt[9] = (f_funcs.get(36, lambda x: 1)(K[2]) *   # K3
                   f_funcs.get(37, lambda x: 1)(K[8]) *   # K9
                   f_funcs.get(38, lambda x: 1)(K[14]) *  # K15
                   (R[1] + R[2] + R[3] + R[4]))
        
        # Уравнение 11: dK11/dt
        dKdt[10] = (f_funcs.get(39, lambda x: 1)(K[2]) *   # K3
                    f_funcs.get(40, lambda x: 1)(K[12]) *  # K13
                    f_funcs.get(41, lambda x: 1)(K[13]) *  # K14
                    (R[1] + R[2] + R[3])) - (f_funcs.get(42, lambda x: 1)(K[14]) * R[4])
        
        # Уравнение 12: dK12/dt
        dKdt[11] = (f_funcs.get(43, lambda x: 1)(K[10]) *  # K11
                    f_funcs.get(44, lambda x: 1)(K[12]) *  # K13
                    f_funcs.get(45, lambda x: 1)(K[13]) *  # K14
                    (R[1] + R[2] + R[3])) - f_funcs.get(46, lambda x: 0)(K[14])
        
        # Уравнение 13: dK13/dt
        dKdt[12] = (f_funcs.get(47, lambda x: 1)(K[1]) *   # K2
                    f_funcs.get(48, lambda x: 1)(K[2]) *   # K3
                    R[2])
        
        # Уравнение 14: dK14/dt
        dKdt[13] = (f_funcs.get(49, lambda x: 1)(K[10]) *  # K11
                    f_funcs.get(50, lambda x: 1)(K[11]) *  # K12
                    f_funcs.get(51, lambda x: 1)(K[12]) *  # K13
                    (R[1] + R[2]))
        
        # Уравнение 15: dK15/dt
        dKdt[14] = (f_funcs.get(52, lambda x: 1)(K[1]) *   # K2
                    f_funcs.get(53, lambda x: 1)(K[2]) *   # K3
                    f_funcs.get(54, lambda x: 1)(K[12]) *  # K13
                    f_funcs.get(55, lambda x: 1)(K[13]) *  # K14
                    (R[1] + R[2]))
        
        return dKdt
    
    return system

def plot_system_solution(system_func, t_span, K0, t_eval=None, figsize=(15, 10)):
    
    sol = solve_ivp(system_func, t_span, K0, t_eval=t_eval, method='RK45')
    
    if not sol.success:
        print(f"Ошибка при решении системы: {sol.message}")
        return None
    
    fig, axes = plt.subplots(5, 3, figsize=figsize)
    axes = axes.flatten()
    labels = [f'$K_{{{i+1}}}(t)$' for i in range(15)]
    
    for i in range(15):
        ax = axes[i]
        ax.plot(sol.t, sol.y[i], 'b-', linewidth=2)
        ax.set_xlabel('Время t', fontsize=10)
        ax.set_ylabel(labels[i], fontsize=10)
        ax.set_title(f'Динамика {labels[i]}', fontsize=12)
        ax.grid(True, alpha=0.3)
    
    for i in range(15, 15):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return sol

if __name__ == "__main__":
    print("Решение системы дифференциальных уравнений...")
    example_usage()
    print("Готово!")