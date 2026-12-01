function [x1, flag] = pkpy_lsq_start(x0, lb, ub)
% The first point lsqnonlin evaluates its function at, from start x0 and bounds lb, ub (the start
% it moved inside the bounds), and its exit flag; residual p - 0.25, MaxIter 0.

first = [];
    function r = f(p)
        if isempty(first)
            first = p;
        end
        r = p - 0.25;
    end
[~, ~, ~, flag] = lsqnonlin(@f, x0, lb, ub, optimset('Display', 'off', 'MaxIter', 0));
x1 = first;
end
