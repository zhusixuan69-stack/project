function y = ar_kalman_denoise(x, noise_ref, ar_order)
    x = x(:);
    noise_ref = noise_ref(:);

    if nargin < 3 || isempty(ar_order)
        ar_order = 10;
    end

    ar_order = max(4, min(ar_order, 18));
    N = length(x);
    if length(noise_ref) < N
        noise_ref = repmat(noise_ref, ceil(N / length(noise_ref)), 1);
    end
    noise_ref = noise_ref(1:N);

    frame_len = 320;   % 20 ms at 16 kHz
    hop = 160;         % 50% overlap
    win = sqrt(hann(frame_len, 'periodic'));

    num_frames = max(1, ceil((N - frame_len) / hop) + 1);
    pad_len = (num_frames - 1) * hop + frame_len - N;
    x_pad = [x; zeros(max(0, pad_len), 1)];
    noise_pad = [noise_ref; zeros(max(0, pad_len), 1)];

    y_acc = zeros(length(x_pad), 1);
    win_acc = zeros(length(x_pad), 1);
    global_noise_var = max(var(noise_ref), 1e-8);

    for k = 1:num_frames
        idx1 = (k - 1) * hop + 1;
        idx2 = idx1 + frame_len - 1;

        frame_x = x_pad(idx1:idx2);
        frame_n = noise_pad(idx1:idx2);
        frame_y = kalman_frame(frame_x, frame_n, ar_order, global_noise_var);

        y_acc(idx1:idx2) = y_acc(idx1:idx2) + frame_y .* win;
        win_acc(idx1:idx2) = win_acc(idx1:idx2) + win.^2;
    end

    nz = win_acc > 1e-10;
    y_acc(nz) = y_acc(nz) ./ win_acc(nz);
    y = y_acc(1:N);

    % Keep the Kalman result conservative. A pure AR estimate can suppress
    % speech detail; mixing back a little observation often improves SNR.
    y = 0.70 * y + 0.30 * x;
end

function y = kalman_frame(frame_x, frame_n, ar_order, global_noise_var)
    frame_x = frame_x(:);
    frame_n = frame_n(:);

    [a, pred_var] = estimate_ar_yw(frame_x, ar_order);
    A = [-a(2:end)'; eye(ar_order - 1), zeros(ar_order - 1, 1)];
    H = [1, zeros(1, ar_order - 1)];

    local_noise_var = max(var(frame_n), 1e-8);
    local_signal_var = max(var(frame_x), 1e-8);
    post_snr = max(local_signal_var / (local_noise_var + eps) - 1, 0);

    % Larger R trusts the AR speech model more and suppresses more noise.
    R = max(local_noise_var * (1.6 + 1.4 / (1 + post_snr)), 0.15 * global_noise_var);
    q0 = max(pred_var * (0.30 + 0.70 * min(post_snr, 6) / 6), 1e-8);
    Q = diag([q0; 1e-7 * ones(ar_order - 1, 1)]);

    state = zeros(ar_order, 1);
    P = eye(ar_order) * local_signal_var;
    y = zeros(size(frame_x));

    I = eye(ar_order);
    for n = 1:length(frame_x)
        state_pred = A * state;
        P_pred = A * P * A' + Q;

        innov = frame_x(n) - H * state_pred;
        innov_var = H * P_pred * H' + R;
        K = (P_pred * H') / (innov_var + eps);

        state = state_pred + K * innov;
        P = (I - K * H) * P_pred * (I - K * H)' + K * R * K';
        y(n) = state(1);
    end
end

function [a, pred_var] = estimate_ar_yw(x, p)
    x = x(:) - mean(x);
    N = length(x);
    if N <= p + 1 || all(abs(x) < 1e-12)
        a = [1; zeros(p, 1)];
        pred_var = 1e-8;
        return;
    end

    r = zeros(p + 1, 1);
    for k = 0:p
        r(k + 1) = (x(1:N-k)' * x(1+k:N)) / N;
    end

    R = toeplitz(r(1:p));
    rhs = -r(2:p + 1);
    a_tail = (R + 1e-6 * eye(p)) \ rhs;
    a = [1; a_tail];
    pred_var = max(r(1) + r(2:p + 1)' * a_tail, 1e-8);
end
