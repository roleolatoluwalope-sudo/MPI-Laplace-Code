# parallel_heat_full.py
from mpi4py import MPI
import numpy as np
import time
import matplotlib.pyplot as plt


# Parameters
ROWS, COLUMNS = 1000, 1000
MAX_TEMP_ERROR = 0.01
max_iterations = 500  # can also ask input()

# MPI setup
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Ensure rows divisible by size
assert ROWS % size == 0, "ROWS must be divisible by number of MPI ranks"
local_rows = ROWS // size

# Allocate arrays with ghost rows
temperature = np.empty((local_rows + 2, COLUMNS + 2))
temperature_last = np.empty((local_rows + 2, COLUMNS + 2))


# Initialize boundaries
def initialize_temperature(temp):
    temp[:, :] = 0.0
    start_row = rank * local_rows
    end_row = start_row + local_rows - 1

    # Right boundary (for local rows)
    for i_local, i_global in enumerate(range(start_row, end_row + 1), start=1):
        temp[i_local, COLUMNS+1] = (100.0 / ROWS) * i_global

    # Bottom boundary (only last rank)
    if rank == size - 1:
        for j in range(COLUMNS+1):
            temp[local_rows, j] = (100.0 / ROWS) * j

initialize_temperature(temperature_last)


# Timing start
if rank == 0:
    start_time = time.time()

# Jacobi iteration
dt = 100.0
iteration = 1

while dt > MAX_TEMP_ERROR and iteration <= max_iterations:
    # Update inner points
    for i in range(1, local_rows + 1):
        for j in range(1, COLUMNS + 1):
            temperature[i, j] = 0.25 * (
                temperature_last[i+1, j] +
                temperature_last[i-1, j] +
                temperature_last[i, j+1] +
                temperature_last[i, j-1]
            )

    # row exchange
    # send top row to previous rank, receive bottom ghost from prev
    if rank > 0:
        comm.Sendrecv(temperature[1, :], dest=rank-1, sendtag=0,
                      recvbuf=temperature[0, :], source=rank-1, recvtag=1)
    # send bottom row to next rank, receive top ghost from next
    if rank < size-1:
        comm.Sendrecv(temperature[local_rows, :], dest=rank+1, sendtag=1,
                      recvbuf=temperature[local_rows+1, :], source=rank+1, recvtag=0)

    # Compute local max error
    local_dt = np.max(np.abs(temperature[1:local_rows+1, 1:COLUMNS+1] -
                             temperature_last[1:local_rows+1, 1:COLUMNS+1]))

    # Copy updated temp into last
    temperature_last[1:local_rows+1, 1:COLUMNS+1] = temperature[1:local_rows+1, 1:COLUMNS+1]

    # Global max error
    dt = comm.allreduce(local_dt, op=MPI.MAX)

    if rank == 0:
        print(f"Iteration {iteration}, dt = {dt:.6f}")

    iteration += 1

# Gather results on root
gathered = None
if rank == 0:
    gathered = np.empty((ROWS+2, COLUMNS+2))

comm.Gather(temperature_last[1:local_rows+1, :], gathered, root=0)

# Timing end
if rank == 0:
    end_time = time.time()
    print(f"Parallel MPI code finished in {end_time - start_time:.2f} seconds")

    # Visualization
    plt.figure(figsize=(8,6))
    plt.imshow(gathered, origin='lower', cmap='hot')
    plt.colorbar(label='Temperature')
    plt.title('2D Heat Distribution')
    plt.savefig('plate.png')
    plt.show()
