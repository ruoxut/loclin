function [sse,nu] = CVloss(x,y,h,a,b,leaveOut)
%CVLOSS Leave-one-out sum of squared errors for local linear regression.
% CVloss(x,y,h,a,b) scores targets in [a,b] using all other observations.
% [rss,nu] = CVloss(x,y,h,a,b,false) includes each target in its pilot
% fit and returns the residual sum of squares and residual degrees of freedom.

if nargin < 6
    leaveOut = true;
else
    validateattributes(leaveOut,{'logical'},{'scalar'});
end
validateattributes(x,{'numeric'},{'real','vector','finite','nonempty'});
validateattributes(y,{'numeric'},{'real','vector','finite','numel',numel(x)});
validateattributes(h,{'numeric'},{'real','scalar','positive','finite'});
validateattributes(a,{'numeric'},{'real','scalar','nonnan'});
validateattributes(b,{'numeric'},{'real','scalar','nonnan','>=',a});
if numel(x) < 2
    error('CVloss:TooFewPoints','Leave-one-out CV needs at least two observations.')
end
x = double(x(:));
y = double(y(:));
y = y - (min(y)/2 + max(y)/2);
h = double(h);
targets = find(x >= a & x <= b);

n = numel(x);
batch = max(1,floor(32768/n));
width = max(x) - min(x);
rescale = width > 0 && (h > width || h < width*sqrt(realmin));
sse = 0;
if leaveOut
    nu = [];
else
    nu = n - numel(targets);  % Rows outside [a,b] are zero in the smoother.
end
for first = 1:batch:numel(targets)
    k = targets(first:min(first+batch-1,end));
    self = k + n*(0:numel(k)-1).';
    u = (x - x(k).') / h;
    w = exp(-0.5*u.^2);
    if rescale
        % Very large or small h need not set the scale of the linear basis.
        u = (x - x(k).') / width;
    end
    if leaveOut
        w(self) = 0;  % Omit just this observation, including when x has ties.
    end

    s = sum(w,1);
    if any(s < sqrt(realmin))
        % Shift the log weights of isolated targets before exponentiating.
        j = find(s < sqrt(realmin));
        dist = abs(x - x(k(j)).');
        dist(k(j) + n*(0:numel(j)-1).') = Inf;
        nearest = min(dist,[],1);
        gap = (dist-nearest)/h;
        logWeight = -0.5*gap.*(gap + 2*(nearest/h));
        logWeight(dist == nearest) = 0;
        w(:,j) = exp(logWeight);
        u(:,j) = (x - x(k(j)).')./nearest;
        u(w == 0) = 0;
        s(j) = sum(w(:,j),1);
    end

    mu = sum(w.*u,1)./s;
    v = u - mu;
    spread = sum((w.*v).*v,1);
    if any(spread < 1e-4*s.*mu.^2)
        % Recenter when a narrow, one-sided neighborhood loses precision.
        v = v - sum(w.*v,1)./s;
        spread = sum((w.*v).*v,1);
    end
    slope = zeros(size(s));
    ok = spread > s.*(n*eps(max(1,abs(mu)))).^2;
    slope(ok) = mu(ok)./spread(ok);  % Otherwise use the local mean.
    L = w.*(1./s - v.*slope);
    L(self) = L(self) - 1;
    residual = sum(L.*y,1);
    sse = sse + sum(residual.^2);
    if ~leaveOut
        % ||I-L||_F^2 = n - 2*trace(L) + ||L||_F^2.
        nu = nu + sum(L(:).^2);
    end
end
end
