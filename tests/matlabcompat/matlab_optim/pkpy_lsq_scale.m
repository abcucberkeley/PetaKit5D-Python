function F = pkpy_lsq_scale(p, x, f, ref, grid)
% the lifetime analysis' scale fit's residual (tests/matlabcompat/test_optim.py, pin problems)
y = interp1(x, f, grid(2 : end) / p(1));
F = [0, p(2) + (1 - p(2)) * y - ref(2 : end)];
F(isnan(F)) = 0;
end
