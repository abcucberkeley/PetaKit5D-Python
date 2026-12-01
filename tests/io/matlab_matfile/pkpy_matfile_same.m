function msg = pkpy_matfile_same(a, b, where)
% '' if a and b are the same MATLAB value: class, size, complexity, sparsity,
% field names and order, and the bits of every value (NaN payloads, -0);
% else a description of the first difference

if nargin < 3
    where = 'value';
end
msg = '';
if ~strcmp(class(a), class(b))
    msg = sprintf('%s: class %s ~= %s', where, class(a), class(b));
    return;
end
if ~isequal(size(a), size(b))
    msg = sprintf('%s: size %s ~= %s', where, mat2str(size(a)), mat2str(size(b)));
    return;
end
if isnumeric(a) || islogical(a) || ischar(a)
    if issparse(a) ~= issparse(b)
        msg = sprintf('%s: sparse %d ~= %d', where, issparse(a), issparse(b));
        return;
    end
    if isnumeric(a) && isreal(a) ~= isreal(b)
        msg = sprintf('%s: isreal %d ~= %d', where, isreal(a), isreal(b));
        return;
    end
    if issparse(a)
        [ia, ja, va] = find(a);
        [ib, jb, vb] = find(b);
        if ~isequal(ia, ib) || ~isequal(ja, jb) || ~isequal(va, vb) || nnz(a) ~= nnz(b)
            msg = sprintf('%s: sparse values differ', where);
        end
        return;
    end
    if isfloat(a)
        bits = 'uint64';
        if isa(a, 'single')
            bits = 'uint32';
        end
        same = isequal(typecast(real(a(:)), bits), typecast(real(b(:)), bits));
        if ~isreal(a)
            same = same && isequal(typecast(imag(a(:)), bits), typecast(imag(b(:)), bits));
        end
    else
        same = isequal(a, b);
    end
    if ~same
        msg = sprintf('%s: values differ', where);
    end
elseif iscell(a)
    for i = 1 : numel(a)
        msg = pkpy_matfile_same(a{i}, b{i}, sprintf('%s{%d}', where, i));
        if ~isempty(msg)
            return;
        end
    end
elseif isstruct(a)
    fa = fieldnames(a);
    fb = fieldnames(b);
    if ~isequal(fa, fb)
        msg = sprintf('%s: fields {%s} ~= {%s}', where, strjoin(fa', ','), strjoin(fb', ','));
        return;
    end
    for i = 1 : numel(a)
        for k = 1 : numel(fa)
            msg = pkpy_matfile_same(a(i).(fa{k}), b(i).(fa{k}), sprintf('%s(%d).%s', where, i, fa{k}));
            if ~isempty(msg)
                return;
            end
        end
    end
elseif isa(a, 'function_handle')
    if ~strcmp(func2str(a), func2str(b))
        msg = sprintf('%s: function %s ~= %s', where, func2str(a), func2str(b));
    end
elseif ~isequal(a, b)
    msg = sprintf('%s: %s values differ', where, class(a));
end

end
