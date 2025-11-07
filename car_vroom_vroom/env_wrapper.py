"""
Wrapper for F1Tenth Gym environment to work with RL algorithms.
"""
import gym
import numpy as np
import os
from typing import Dict, Any, Tuple, Optional


class F1TenthEnvWrapper(gym.Env):
    """
    Wrapper for F1Tenth gym environment that provides:
    - Proper observation and action spaces
    - Reward shaping for training
    - State normalization
    - Episode termination on time limit
    """
    
    def __init__(self, map_path: str, map_ext: str = '.png', num_agents: int = 1, waypoints_path: Optional[str] = None, max_episode_seconds: float = 300.0, sim_dt: float = 0.01, max_speed: float = 5.0, track_width: float = 3.0):
        """
        Initialize the F1Tenth environment wrapper.
        
        Args:
            map_path: Path to the map file (without extension)
            map_ext: Map image extension
            num_agents: Number of agents (1 for training)
            waypoints_path: Optional path to centerline waypoints CSV file (x_m, y_m format) for track progress reward
            max_episode_seconds: Time limit for an episode in seconds (default: 300.0 = 5 minutes)
            sim_dt: Assumed simulator step in seconds used for time accumulation
            max_speed: Maximum speed in m/s (default: 5.0)
            track_width: Estimated track width in meters (default: 3.0) for centering reward calculation
        """
        super().__init__()
        
        self.env = gym.make('f110_gym:f110-v0',
                           map=map_path,
                           map_ext=map_ext,
                           num_agents=num_agents)
        
        # Episode timing
        self.max_episode_seconds = float(max_episode_seconds)
        self.sim_dt = float(sim_dt)
        self.step_count = 0
        self.max_speed = float(max_speed)
        self.track_width = float(track_width)
        self.center_threshold = 0.2 * self.track_width  # 20% of track width from center
        
        # Action space: [steering_angle, speed]
        # Steering: -0.4189 to 0.4189 radians (-24 to 24 degrees)
        # Speed: 0.0 to max_speed m/s
        self.action_space = gym.spaces.Box(
            low=np.array([-0.4189, 0.0]),
            high=np.array([0.4189, self.max_speed]),
            dtype=np.float32
        )
        
        # Reset environment to get observation shape
        # Use default starting position if available
        if hasattr(self.env, 'start_xs') and len(self.env.start_xs) > 0:
            init_pose = np.array([[self.env.start_xs[0], self.env.start_ys[0], self.env.start_thetas[0]]])
        else:
            init_pose = np.array([[0.0, 0.0, 0.0]])
        temp_obs, _, _, _ = self.env.reset(init_pose)
        
        # Observation space: Lidar scan (default 1080 beams)
        scan_beams = len(temp_obs['scans'][0])
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(scan_beams,),
            dtype=np.float32
        )
        
        self.scan_beams = scan_beams
        self.max_range = 30.0
        self.prev_progress = 0.0
        self.prev_steer = 0.0
        self.prev_prev_steer = 0.0  # Track steering history for oscillation detection
        
        # Calculate lidar indices for ±90 degrees

        # Scan range: -2.35 to +2.35 radians, with 0 = forward
        # For ±90 degrees (±π/2 ≈ ±1.57 radians from forward):
        scan_fov = 4.7  # radians (270 degrees)
        angle_min = -scan_fov / 2.0  # -2.35 radians
        angle_inc = scan_fov / scan_beams  # angle increment per beam
        
        # Left side: +90 degrees from forward = +π/2 radians
        left_90_angle = np.pi / 2.0  # 90 degrees in radians
        left_90_idx_center = int((left_90_angle - angle_min) / angle_inc)
        # Use a small window (±5 degrees) around 90 degrees for robustness
        window_angle = 5.0 * np.pi / 180.0  # 5 degrees in radians
        window_size = int(window_angle / angle_inc)  # ~5 degrees in beam indices
        self.left_90_idx_start = np.clip(left_90_idx_center - window_size, 0, scan_beams - 1)
        self.left_90_idx_end = np.clip(left_90_idx_center + window_size, 0, scan_beams - 1)
        
        # Right side: -90 degrees from forward = -π/2 radians
        right_90_angle = -np.pi / 2.0  # -90 degrees in radians
        right_90_idx_center = int((right_90_angle - angle_min) / angle_inc)
        # Use a small window (±5 degrees) around -90 degrees for robustness
        self.right_90_idx_start = np.clip(right_90_idx_center - window_size, 0, scan_beams - 1)
        self.right_90_idx_end = np.clip(right_90_idx_center + window_size, 0, scan_beams - 1)
        
        # Waypoint-based progress tracking
        self.waypoints = None
        self.waypoint_distances = None  # Cumulative distances along waypoints
        self.use_centerline_progress = False
        if waypoints_path and os.path.exists(waypoints_path):
            self._load_waypoints(waypoints_path)
            self.use_centerline_progress = True
        
        # Episode tracking for statistics
        self.episode_reward = 0.0
        self.episode_start_time = 0.0
    
    def _load_waypoints(self, waypoints_path: str):
        """Load centerline waypoints from CSV file."""
        try:
            # Read CSV file, skip header if present
            data = np.loadtxt(waypoints_path, delimiter=',', skiprows=1, comments='#')
            if data.ndim == 1:
                data = data.reshape(1, -1)
            
            # Extract x, y coordinates (first two columns)
            self.waypoints = data[:, :2].astype(np.float32)
            
            # Compute cumulative distances along waypoints
            self.waypoint_distances = np.zeros(len(self.waypoints))
            for i in range(1, len(self.waypoints)):
                dist = np.linalg.norm(self.waypoints[i] - self.waypoints[i-1])
                self.waypoint_distances[i] = self.waypoint_distances[i-1] + dist
            
            print(f"Loaded {len(self.waypoints)} waypoints from {waypoints_path}")
        except Exception as e:
            print(f"Warning: Failed to load waypoints from {waypoints_path}: {e}")
            self.waypoints = None
            self.waypoint_distances = None
            self.use_centerline_progress = False
    
    def _compute_centerline_progress(self, x: float, y: float) -> float:
        """
        Compute progress along centerline by finding closest waypoint and using cumulative distance.
        
        Returns:
            Cumulative distance along centerline (or waypoint index if distances unavailable)
        """
        if self.waypoints is None or len(self.waypoints) == 0:
            # Fallback to x-coordinate if no waypoints
            return x
        
        # Find closest waypoint
        car_pos = np.array([x, y])
        distances = np.linalg.norm(self.waypoints - car_pos, axis=1)
        closest_idx = np.argmin(distances)
        
        # Use cumulative distance if available, otherwise use index
        if self.waypoint_distances is not None:
            progress = self.waypoint_distances[closest_idx]
        else:
            progress = float(closest_idx)
        
        return progress
        
    def reset(self, poses: Optional[np.ndarray] = None) -> np.ndarray:
        """Reset the environment."""
        if poses is None:
            # Use the environment's default starting position if available
            # This is typically x=-1.0, y=0.0, theta=0.0 for Spielberg map
            if hasattr(self.env, 'start_xs') and len(self.env.start_xs) > 0:
                poses = np.array([[self.env.start_xs[0], self.env.start_ys[0], self.env.start_thetas[0]]])
            else:
                poses = np.array([[0.0, 0.0, 0.0]])
        
        obs, _, done, info = self.env.reset(poses)
        # Initialize prev_progress from actual starting position
        if self.use_centerline_progress:
            x = obs['poses_x'][0] if 'poses_x' in obs else 0.0
            y = obs['poses_y'][0] if 'poses_y' in obs else 0.0
            self.prev_progress = self._compute_centerline_progress(x, y)
        else:
            self.prev_progress = obs['poses_x'][0] if 'poses_x' in obs else 0.0
        self.step_count = 0
        self.prev_steer = 0.0
        self.prev_prev_steer = 0.0  # Track steering history for oscillation detection
        self.episode_reward = 0.0
        self.episode_start_time = 0.0
        # Reset episode done flag
        self._episode_done = False
        self._last_obs = None
        self._last_info = {}
        
        normalized_obs = self._normalize_obs(obs['scans'][0])
        self._last_obs = normalized_obs
        return normalized_obs
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Take a step in the environment."""
        # If already done (from previous step), don't take another step
        # This prevents the environment from continuing after a crash
        if hasattr(self, '_episode_done') and self._episode_done:
            # Return the last observation with done=True to signal reset needed
            return self._last_obs, 0.0, True, self._last_info
        
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        obs, original_reward, done, info = self.env.step(np.array([action]))
        
        # Time accumulation
        self.step_count += 1
        elapsed = self.step_count * self.sim_dt
        time_limit_reached = elapsed >= self.max_episode_seconds
        
        # Normalize observation
        normalized_obs = self._normalize_obs(obs['scans'][0])
        
        # Compute shaped reward and components
        shaped_reward, reward_components = self._compute_reward(original_reward, obs, done, info, action)
        
        # Add crash penalty if crashed
        crash_penalty = 0.0
        min_distance = np.min(obs['scans'][0])
        crashed = bool(done and (original_reward < 0 or min_distance < 0.3))
        if crashed:
            crash_penalty = -10000.0  # Very large penalty for crashing
            shaped_reward += crash_penalty
            reward_components['crash'] = crash_penalty
            reward_components['total'] = shaped_reward  # Update total to include crash penalty
        else:
            reward_components['crash'] = 0.0
        
        # Track episode reward
        self.episode_reward += shaped_reward
        
        # Store reward components in info for logging
        info = dict(info or {})
        info['reward_components'] = reward_components
        
        # Check if crashed (already computed above with crash penalty)
        # Episodes end on crash or time limit (3 minutes)
        final_done = bool(done or time_limit_reached)
        
        # Store done state to prevent further steps
        self._episode_done = final_done
        
        if final_done:
            # Create new info dict, preserving reward_components
            info = dict(info or {})
            info['reward_components'] = reward_components  # Always include latest reward components
            info['episode_reward'] = self.episode_reward
            info['episode_duration'] = elapsed
            info['crashed'] = crashed
            info['time_limit_reached'] = time_limit_reached and not crashed
            self._last_info = info
            
            # Print episode statistics with reward breakdown
            crash_status = "CRASHED" if crashed else "TIME LIMIT"
            time_before_crash = elapsed if crashed else "N/A"
            print(f"[Episode End] Total Reward: {self.episode_reward:.2f}, Duration: {elapsed:.2f}s, Status: {crash_status}")
            print(f"  Reward breakdown: Progress={reward_components['progress']:.3f}, "
                  f"Speed={reward_components['speed']:.3f}, "
                  f"Safety={reward_components['safety']:.3f}, "
                  f"Center={reward_components['center']:.3f}, "
                  f"Smooth={reward_components['smooth']:.3f}, "
                  f"Crash={reward_components.get('crash', 0.0):.3f}, "
                  f"Total={reward_components['total']:.3f}")
        
        # Store last observation for potential repeat calls after done
        self._last_obs = normalized_obs
        
        return normalized_obs, shaped_reward, final_done, info
    
    def _normalize_obs(self, scan: np.ndarray) -> np.ndarray:
        """Normalize lidar scan to [0, 1] range."""
        normalized = np.clip(scan / self.max_range, 0.0, 1.0)
        return normalized.astype(np.float32)
    
    def _compute_reward(self, original_reward: float, obs: Dict, done: bool, info: Dict, action: np.ndarray) -> float:
        """
        Reward components:
        - Progress: centerline-based progress (if waypoints provided) or x-axis delta, with higher weight
        - Speed reward
        - Safety from lidar clearance
        - Centering: penalize left/right lidar imbalance
        - Smoothness: penalize steering magnitude and change
        
        Note: No crash penalty applied - reward is computed normally even on crash steps.
        The crash is signaled by done=True, not by a penalty reward.
        """
        # Progress reward - use centerline progress if waypoints available, else x-coordinate
        if self.use_centerline_progress:
            x = obs['poses_x'][0]
            y = obs['poses_y'][0] if 'poses_y' in obs else 0.0
            current_progress = self._compute_centerline_progress(x, y)
        else:
            current_progress = obs['poses_x'][0]
        
        # Only reward forward progress (positive delta)
        progress_delta = current_progress - self.prev_progress
        # Handle wrap-around for closed-loop tracks (if progress decreases significantly, assume new lap)
        if (progress_delta < 0 and self.use_centerline_progress and 
            self.waypoint_distances is not None and len(self.waypoint_distances) > 0):
            # If progress decreases by more than half the track length, likely completed a lap
            if abs(progress_delta) > self.waypoint_distances[-1] * 0.5:
                # Likely completed a lap, add total track length
                progress_delta += self.waypoint_distances[-1]
        
        progress_reward = max(0.0, progress_delta) * 40.0  # Only reward forward progress (same weight)
        self.prev_progress = current_progress
        
        # Speed reward
        speed = obs['linear_vels_x'][0]
        speed_reward = speed * 0.5
        
        # Safety reward - encourage maintaining distance from walls
        # Thresholds are proportional to track width for different track sizes
        scan = obs['scans'][0]
        min_distance = np.min(scan)
        safety_reward = 0.0
        
        # Scale thresholds with track width (for 3m track: 1.5, 0.8, 0.5, 0.2)
        # For 1m track: 0.5, 0.27, 0.17, 0.1
        generous_threshold = 0.5 * self.track_width
        approaching_threshold = 0.27 * self.track_width
        close_threshold = 0.17 * self.track_width
        very_close_threshold = 0.1  # Minimum safety threshold (0.1m regardless of track width)
        
        if min_distance > generous_threshold:
            # Small bonus for maintaining generous clearance
            safety_reward = 0.2
        elif min_distance < very_close_threshold:
            # Reduced penalty for very close proximity (< 0.1m)
            safety_reward = -1.0  # Reduced from -2.0
        elif min_distance < close_threshold:
            # Reduced penalty for being close
            safety_reward = -0.3  # Reduced from -0.5
        elif min_distance < approaching_threshold:
            # Very small penalty when approaching walls
            safety_reward = -0.05  # Reduced from -0.1
        
        # Centering: use lidar readings at ±90 degrees (perpendicular to car)
        # This gives a direct measure of distance to walls on left and right sides
        # Use mean of small window around ±90 degrees for robustness
        left_scan_window = scan[self.left_90_idx_start:self.left_90_idx_end+1]
        right_scan_window = scan[self.right_90_idx_start:self.right_90_idx_end+1]
        left_distance = float(np.mean(left_scan_window)) * self.max_range  # Convert from normalized to meters
        right_distance = float(np.mean(right_scan_window)) * self.max_range  # Convert from normalized to meters
        
        # Calculate lateral deviation: difference in distances indicates how off-center we are
        # If left_distance > right_distance, car is too far right (positive deviation)
        # If right_distance > left_distance, car is too far left (negative deviation)
        distance_diff = abs(left_distance - right_distance)
        
        # Estimate lateral deviation from center
        # For a centered car on a track, left and right distances should be roughly equal
        # The difference directly correlates to lateral position
        # Use average distance as reference to normalize
        avg_distance = (left_distance + right_distance) / 2.0
        
        if avg_distance > 0.1:  # Avoid division by very small numbers
            # Normalized asymmetry: 0 = perfectly centered, 1 = very off-center
            normalized_asymmetry = distance_diff / avg_distance
            # Convert to estimated lateral deviation in meters
            # For small angles, distance_diff ≈ 2 * lateral_deviation
            # Use less conservative estimate for more aggressive centering
            estimated_deviation = distance_diff / 2.0  # Direct estimate, more accurate
        else:
            # Too close to walls, assume max deviation
            estimated_deviation = self.track_width
        
        # Aggressive centering: narrow threshold, large rewards/penalties
        center_threshold_tight = self.center_threshold * 0.75  # 15% of track width (very tight)
        
        if estimated_deviation <= center_threshold_tight:
            # Within tight threshold - large reward for staying precisely centered
            # Exponential reward: much higher reward when perfectly centered
            normalized_centering = 1.0 - (estimated_deviation / center_threshold_tight)
            center_reward = 3.0 * (normalized_centering ** 2)  # Quadratic: max +3.0 when perfectly centered
        else:
            # Outside threshold - small penalty that increases with deviation
            excess_deviation = estimated_deviation - center_threshold_tight
            # Much smaller penalty scale
            penalty_scale = 0.5  # Reduced penalty multiplier (was 5.0)
            # Cap the penalty to prevent huge negatives
            center_reward = -penalty_scale * min((excess_deviation / self.track_width) ** 1.5, 1.0)  # Capped penalty
        
        # Smoothness: penalize excessive wiggling/oscillation while allowing necessary turns
        steer = float(action[0]) if action.ndim == 1 else float(action[0][0])
        steer_change = abs(steer - self.prev_steer)
        
        # Small penalty for steering magnitude - only penalize very large angles
        # Allow normal steering (0-0.2 rad) without penalty, penalize only larger angles
        steer_magnitude_penalty = -0.1 * max(0.0, abs(steer) - 0.2)  # Only penalize if > 0.2 rad
        
        # Moderate penalty for rapid steering changes - but allow gradual changes
        steer_change_penalty = -0.15 * max(0.0, steer_change - 0.1)  # Only penalize if change > 0.1 rad
        
        # Detect oscillations: penalize rapid direction changes (steering sign flips)
        # Only penalize if the change is rapid AND significant
        oscillation_penalty = 0.0
        if abs(self.prev_steer) > 0.1 and abs(steer) > 0.1:  # Both are significant
            # Check if steering direction changed rapidly (sign flip with large change)
            if ((self.prev_steer > 0 and steer < 0) or (self.prev_steer < 0 and steer > 0)) and steer_change > 0.15:
                # Rapid oscillation detected - moderate penalty
                oscillation_penalty = -0.8
            # Also penalize zigzag patterns if they're rapid
            elif abs(self.prev_prev_steer) > 0.1 and steer_change > 0.15:
                # Check for zigzag pattern: left -> right -> left or right -> left -> right
                if ((self.prev_prev_steer > 0 and self.prev_steer < 0 and steer > 0) or
                    (self.prev_prev_steer < 0 and self.prev_steer > 0 and steer < 0)):
                    oscillation_penalty = -0.5  # Penalty for zigzag pattern
        
        smooth_penalty = steer_magnitude_penalty + steer_change_penalty + oscillation_penalty
        
        # Update steering history
        self.prev_prev_steer = self.prev_steer
        self.prev_steer = steer
        
        # Scale centering reward to use full range [-0.025, 0.025]
        # Map: +3.0 (perfectly centered) -> +0.025, -0.5 (max penalty) -> -0.025
        if center_reward >= 0:
            # Positive rewards: scale from [0, 3.0] to [0, 0.025]
            center_reward_scaled = center_reward * (0.025 / 3.0)
        else:
            # Negative penalties: scale from [-0.5, 0] to [-0.025, 0]
            center_reward_scaled = center_reward * (0.025 / 0.5)
        center_reward_scaled = np.clip(center_reward_scaled, -0.025, 0.025)
        
        total_reward = progress_reward + speed_reward + safety_reward + center_reward_scaled + smooth_penalty
        
        # Store reward components for logging (show original center_reward for debugging)
        reward_components = {
            'progress': progress_reward,
            'speed': speed_reward,
            'safety': safety_reward,
            'center': center_reward_scaled,  # Scaled down by factor of 5
            'center_original': center_reward,  # Keep original for reference
            'smooth': smooth_penalty,
            'total': total_reward
        }
        
        return total_reward, reward_components
    
    def render(self, mode='human'):
        """Render the environment."""
        return self.env.render(mode=mode)
    
    def close(self):
        """Close the environment."""
        self.env.close()

