function F = pkpy_lsq_mode(p, x, f)
% the lifetime analysis' mode fit's residual (tests/matlabcompat/test_optim.py, pin problems)
F = (p(1) * (0.5 * (1 + erf((x - p(2)) / sqrt(2) / p(3)))) - f) / numel(x);
F(x > p(2)) = 0;
end
