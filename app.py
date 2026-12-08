#app.py
import streamlit as st
import numpy as np
import joblib
from collections import deque

# Step 1 - Load Q-Table

q_table = joblib.load("robot_q_table.pkl")


# Step 2 - Define environment

grid_size = 5

start = (0, 0)
goal = (4, 4)

obstacles = [
    (1, 1),
    (2, 1),
    (3, 3)
]

actions = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1)
}


# Step 3 - Convert position into state

def get_state(position):

    return position[0] * grid_size + position[1]


# Step 4 - Get valid movements

def get_neighbors(position):

    neighbors = []

    for action, movement in actions.items():

        new_position = (
            position[0] + movement[0],
            position[1] + movement[1]
        )

        if (
            0 <= new_position[0] < grid_size and
            0 <= new_position[1] < grid_size and
            new_position not in obstacles
        ):

            neighbors.append((action, new_position))

    return neighbors


# Step 5 - Find route using learned Q-Table

def get_learned_path():

    position = start

    path = [start]

    visited = {start}

    for step in range(grid_size * grid_size):

        if position == goal:
            return path

        state = get_state(position)

        neighbors = [
            (action, next_position)
            for action, next_position in get_neighbors(position)
            if next_position not in visited
        ]

        if not neighbors:
            break

        # Choose the best learned action

        action, next_position = max(
            neighbors,
            key=lambda item: q_table[state, item[0]]
        )

        position = next_position

        path.append(position)

        visited.add(position)

    # Safe fallback if the learned route gets stuck

    queue = deque([(start, [start])])

    visited_bfs = {start}

    while queue:

        position, current_path = queue.popleft()

        if position == goal:
            return current_path

        for action, next_position in get_neighbors(position):

            if next_position not in visited_bfs:

                visited_bfs.add(next_position)

                queue.append((
                    next_position,
                    current_path + [next_position]
                ))

    return []


# Step 6 - Application title

st.title("Smart Robot Path Finder")

st.write(
    "View the route learned by the robot using Q-Learning."
)


# Step 7 - Display grid button

if st.button("Show Learned Robot Path"):

    path = get_learned_path()

    if path:

        st.success("Robot found a route to the destination!")

        st.write("Learned Robot Path:")

        st.write(" → ".join(str(p) for p in path))

        st.write("Total Steps:", len(path) - 1)

        st.subheader("Robot Grid")

        # Display 5 x 5 grid

        for row in range(grid_size):

            cols = st.columns(grid_size)

            for col in range(grid_size):

                position = (row, col)

                if position == start:
                    label = "🟢 START"

                elif position == goal:
                    label = "🏁 GOAL"

                elif position in obstacles:
                    label = "🧱 BLOCK"

                elif position in path:
                    label = "🤖 PATH"

                else:
                    label = "⬜"

                cols[col].markdown(
                    f"""
                    <div style="
                        border: 1px solid gray;
                        border-radius: 8px;
                        padding: 12px 2px;
                        text-align: center;
                        min-height: 65px;
                        font-size: 13px;
                    ">
                        {label}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    else:

        st.error("No route found!")
