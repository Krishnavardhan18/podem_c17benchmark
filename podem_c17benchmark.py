# PODEM ATPG for C17 Benchmark Circuit

from enum import Enum
from copy import deepcopy

class Value(Enum):
    ZERO = 0
    ONE = 1
    D = 2      # 1/0 (good/faulty)
    D_BAR = 3  # 0/1 (good/faulty)
    X = 4      # Unknown

class Gate:
    def __init__(self, gate_type, name, inputs):
        self.type = gate_type
        self.name = name
        self.inputs = inputs
        self.output_val = Value.X
        self.level = None

class Circuit:
    def __init__(self):
        self.gates = {}
        self.pi = []
        self.po = []
        self.pi_values = {}
        self.wire_values = {}
        
    def build_c17(self):
        self.pi = ['a', 'b', 'c', 'd', 'e']
        self.po = ['y1', 'y2']
        
        # Initialize all wires to X
        for p in self.pi:
            self.wire_values[p] = Value.X
            
        self.gates['g1'] = Gate('NAND', 'n1', ['a', 'b'])
        self.gates['g2'] = Gate('NAND', 'n2', ['c', 'd'])
        self.gates['g3'] = Gate('NAND', 'n3', ['n1', 'e'])
        self.gates['g4'] = Gate('NAND', 'n4', ['n2', 'e'])
        self.gates['g5'] = Gate('NAND', 'y1', ['n1', 'n2'])
        self.gates['g6'] = Gate('NAND', 'y2', ['n3', 'n4'])
        
        for gate in self.gates.values():
            self.wire_values[gate.name] = Value.X
            
        self._levelize()
        
    def _levelize(self):
        levels = {pi: 0 for pi in self.pi}
        
        changed = True
        while changed:
            changed = False
            for gate in self.gates.values():
                if all(inp in levels for inp in gate.inputs):
                    new_level = max(levels[inp] for inp in gate.inputs) + 1
                    if gate.name not in levels or levels[gate.name] < new_level:
                        levels[gate.name] = new_level
                        gate.level = new_level
                        changed = True
                        
    def evaluate_gate(self, gate_type, inputs):
        if Value.X in inputs:
            return Value.X
            
        # Check for D values
        has_d = Value.D in inputs or Value.D_BAR in inputs
        
        if gate_type == 'NAND':
            # NAND truth table with D-algebra
            if all(v == Value.ONE for v in inputs):
                return Value.ZERO
            elif all(v in [Value.ONE, Value.D] for v in inputs) and Value.D in inputs:
                return Value.D_BAR
            elif all(v in [Value.ONE, Value.D_BAR] for v in inputs) and Value.D_BAR in inputs:
                return Value.D
            elif Value.ZERO in inputs:
                return Value.ONE
            else:
                return Value.X
                
        return Value.X
    
    def imply(self):
        changed = True
        iterations = 0
        max_iter = 20
        
        while changed and iterations < max_iter:
            changed = False
            iterations += 1
            
            for gate in sorted(self.gates.values(), key=lambda g: g.level):
                input_vals = [self.wire_values[inp] for inp in gate.inputs]
                new_val = self.evaluate_gate(gate.type, input_vals)
                
                if new_val != self.wire_values[gate.name]:
                    # Check for conflict
                    if self.wire_values[gate.name] != Value.X and new_val != Value.X:
                        if new_val != self.wire_values[gate.name]:
                            return False  # Conflict detected
                    
                    self.wire_values[gate.name] = new_val
                    changed = True
                    
        return True
    
    def set_pi(self, pi_name, value):
        if value == 0:
            self.wire_values[pi_name] = Value.ZERO
        elif value == 1:
            self.wire_values[pi_name] = Value.ONE
        else:
            self.wire_values[pi_name] = Value.X
            
        self.pi_values[pi_name] = value

class PODEM:
    def __init__(self, circuit):
        self.circuit = circuit
        self.fault_node = None
        self.fault_value = None
        self.decision_tree = []
        
    def activate_fault(self, node, stuck_at):
        self.fault_node = node
        self.fault_value = stuck_at
        
        # Set fault site to opposite of stuck-at value
        if stuck_at == 0:
            self.circuit.wire_values[node] = Value.D
        else:
            self.circuit.wire_values[node] = Value.D_BAR
            
    def get_objective(self):
        # Check if fault is activated
        fault_val = self.circuit.wire_values[self.fault_node]
        
        if fault_val == Value.X:
            # activate fault
            target_val = 1 if self.fault_value == 0 else 0
            return (self.fault_node, target_val)
        
        # Check if D-frontier exists (gates with D/D_BAR at input but X at output)
        d_frontier = []
        for gate in self.circuit.gates.values():
            inputs = [self.circuit.wire_values[inp] for inp in gate.inputs]
            output = self.circuit.wire_values[gate.name]
            
            if output == Value.X and (Value.D in inputs or Value.D_BAR in inputs):
                d_frontier.append(gate)
        
        if not d_frontier:
            # Check if D reached output
            for po in self.circuit.po:
                po_val = self.circuit.wire_values[po]
                if po_val == Value.D or po_val == Value.D_BAR:
                    return None  
            
            return ('fail', None)  # Cannot propagate
        
        # Select gate from D-frontier and set controlling value
        gate = d_frontier[0]
        # For NAND, need all inputs = 1 to propagate
        for inp in gate.inputs:
            if self.circuit.wire_values[inp] == Value.X:
                return (inp, 1)
        
        return ('fail', None)
    
    def backtrace(self, objective_node, objective_val):
        current = objective_node
        target = objective_val

        if current in self.circuit.pi:
            return (current, target)

        driving_gate = None
        for gate in self.circuit.gates.values():
            if gate.name == current:
                driving_gate = gate
                break
        
        if not driving_gate:
            return (current, target)
        
        inversion = 1 if driving_gate.type == 'NAND' else 0
        
        # Select input with X value
        for inp in driving_gate.inputs:
            if self.circuit.wire_values[inp] == Value.X:
                # Recursively backtrace
                new_target = target ^ inversion
                return self.backtrace(inp, new_target)
        
        # If no X input, pick first input
        if driving_gate.inputs:
            new_target = target ^ inversion
            return self.backtrace(driving_gate.inputs[0], new_target)
        
        return (current, target)
    
    def podem_recursive(self, depth=0):
        if depth > 15: 
            return False
        
        # Step 1: Get objective
        obj = self.get_objective()
        
        if obj is None:
            return True  # Test found
        
        if obj[0] == 'fail':
            return False  # Cannot proceed
        
        obj_node, obj_val = obj
        
        # Step 2: Backtrace to PI
        pi, pi_val = self.backtrace(obj_node, obj_val)
        
        # Save current state
        saved_state = deepcopy(self.circuit.wire_values)
        saved_pi = deepcopy(self.circuit.pi_values)
        
        # Step 3: Try setting PI to calculated value
        self.circuit.set_pi(pi, pi_val)
        
        # Step 4: Imply
        if self.circuit.imply():
            if self.podem_recursive(depth + 1):
                return True
        
        # Step 5: Backtrack - try opposite value
        self.circuit.wire_values = deepcopy(saved_state)
        self.circuit.pi_values = deepcopy(saved_pi)
        
        opposite_val = 1 - pi_val
        self.circuit.set_pi(pi, opposite_val)
        
        if self.circuit.imply():
            if self.podem_recursive(depth + 1):
                return True
        
        # Both failed - backtrack
        self.circuit.wire_values = saved_state
        self.circuit.pi_values = saved_pi
        
        return False
    
    def generate_test(self, fault_node, stuck_at):
        # Reset circuit
        for wire in self.circuit.wire_values:
            self.circuit.wire_values[wire] = Value.X
        self.circuit.pi_values = {}
        
        # Activate fault
        self.activate_fault(fault_node, stuck_at)
        
        # Run PODEM
        success = self.podem_recursive()
        
        if success:
            # Extract test pattern
            pattern = {}
            for pi in self.circuit.pi:
                val = self.circuit.pi_values.get(pi, 'X')
                pattern[pi] = val
            return pattern
        
        return None


def main():
    ckt = Circuit()
    ckt.build_c17()
    atpg = PODEM(ckt)
    faults = [
        ('a', 0), ('a', 1),
        ('b', 0), ('b', 1),
        ('c', 0), ('c', 1),
        ('d', 0), ('d', 1),
        ('e', 0), ('e', 1),
        ('n1', 1),
        ('n2', 1),
        ('n3', 1),
        ('n4', 1),
        ('y1', 1),
        ('y2', 1)
    ]
    
    print("PODEM ATPG - C17 BENCHMARK...\n")
    print(f"Total Faults to Test: {len(faults)}\n")
    
    detected = 0
    undetected = 0
    
    for fault_node, stuck_at in faults:
        test_pattern = atpg.generate_test(fault_node, stuck_at)
        
        if test_pattern:
            detected += 1
            pattern_str = ''.join(str(test_pattern.get(pi, 'X')) for pi in ckt.pi)
            print(f"Fault: {fault_node} stuck-at-{stuck_at}")
            print(f"  Test Pattern: {' '.join(ckt.pi)} = {' '.join(map(str, [test_pattern.get(pi, 'X') for pi in ckt.pi]))}")
            print(f"  Status: DETECTED\n")
        else:
            undetected += 1
            print(f"Fault: {fault_node} stuck-at-{stuck_at}")
            print(f"  Status: UNDETECTABLE\n")
    
    print(f"Test Generation Completed...\n")
    print(f"Detected: {detected}/{len(faults)}")
    print(f"Fault Coverage: {(detected/len(faults)*100):.1f}%\n")

if __name__ == "__main__":
    main()
