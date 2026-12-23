function [t,f1,f2] = loclin(X,Y,a,b)
%LOCLIN Ridged local linear mean and local quadratic first derivative.
% [t,f1,f2] = loclin(X,Y) uses the central 95% of X for the 200-point grid.
% [t,f1,f2] = loclin(X,Y,a,b) evaluates on [a,b]. All data enter each fit.

narginchk(2,4)
validateattributes(X,{'numeric'},{'real','vector','finite','nonempty'});
validateattributes(Y,{'numeric'},{'real','vector','finite','numel',numel(X)});
X = double(X(:));
Y = double(Y(:));
nDistinct = numel(unique(X));
if nDistinct < 4
    error('loclin:TooFewPoints','At least four distinct X values are required.')
end
if nargin == 2
    bounds = quantile(X,[0.025 0.975]);
    a = bounds(1);
    b = bounds(2);
elseif nargin == 3
    error('loclin:MissingBound','Specify both interval endpoints or neither.')
end
validateattributes(a,{'numeric'},{'real','scalar','finite'});
validateattributes(b,{'numeric'},{'real','scalar','finite','>',a});
a = double(a);
b = double(b);
span = b-a;
targets = find(X >= a & X <= b);
if isempty(targets) || ~isfinite(span)
    error('loclin:InvalidInterval','The interval must have finite width and contain data.')
end
t = linspace(a,b,200).';
if nargout < 2
    return
end

% Response offsets and common scales cancel in the bandwidth ratios.
offset = min(Y)/2 + max(Y)/2;
Y = Y - offset;
amplitude = max(abs(Y));
if amplitude == 0
    f1 = repmat(offset,size(t));
    f2 = zeros(size(t));
    return
end
Y = Y / amplitude;

% Cross-validated pilot and effective residual degrees of freedom.
hCV = span/2;
if nDistinct > 4
    objective = @(h) CVloss(X,Y,h,a,b);
    opts = optimset('Display','off','MaxIter',20);
    hCV = fminbnd(objective,span/sqrt(nDistinct),hCV,opts);
end
[rss,nu] = CVloss(X,Y,hCV,a,b,false);
h1 = 2*span;
h2 = 2*span;
if nu > 0 && rss > nu*(32*eps)^2
    variance = rss/nu;
    h3 = cubicBandwidth(X,Y,targets,variance,span,nDistinct);
    % Work in local units. Convert the derivative scales in the bandwidths.
    scale = min(h3,max(X)-min(X));
    d2 = zeros(size(targets));
    d3 = zeros(size(targets));
    for j = 1:numel(targets)
        dx = X - X(targets(j));
        c = weightedFit(dx/scale,Y,exp(-0.25*(dx/h3).^2),3);
        d2(j) = 2*c(3);
        d3(j) = 6*c(4);
    end
    if any(d2)
        h1 = scale^(4/5)*(variance/(2*sqrt(pi)*sum(d2.^2)))^(1/5);
    end
    if any(d3)
        h2 = 0.8843*scale^(6/7)*(variance/sum(d3.^2))^(1/7);
    end
end

delta = nDistinct^(-2);
f1 = gridFit(X,Y,t,h1,1,delta,amplitude,offset);
if nargout > 2
    f2 = gridFit(X,Y,t,h2,2,delta,amplitude,0);
end
end

function h = cubicBandwidth(x,y,targets,variance,span,nDistinct)
% Estimate n*Theta_24 from a quartic in centered, scaled coordinates.
h = 2*span;
if nDistinct == 4
    return  % The fourth derivative is unidentified.
end
z = x - (min(x)/2 + max(x)/2);
scale = max(abs(z));
z = z/scale;
[c,logDet] = weightedFit(z,y,ones(size(x)),4);
% The original quartic denominator has a 1e-4 floor in raw x units.
logDet = logDet + 20*log(scale);
c = c*exp(min(0,logDet-log(1e-4)));
z = z(targets);
d2 = 2*c(3) + z.*(6*c(4) + z*(12*c(5)));
theta24 = sum(d2)*(24*c(5));
if theta24 > 0
    factor = 15/(16*sqrt(pi));
elseif theta24 < 0
    factor = 3/(8*sqrt(pi));
else
    return
end
h = scale^(6/7)*(factor*variance/abs(theta24))^(1/7);
end

function f = gridFit(x,y,t,h,degree,delta,amplitude,offset)
scale = min(h,max(x)-min(x));
% Undo both the basis scaling and the Gaussian normalization in det(A'*W*A).
logScale = (degree+1)*(degree*log(scale) - log(h) - 0.5*log(2*pi));
logDelta = log(delta);
f = zeros(size(t));
for j = 1:numel(t)
    dx = x - t(j);
    [c,logDet] = weightedFit(dx/scale,y,exp(-0.25*(dx/h).^2),degree);
    if degree == 1
        value = offset + amplitude*c(1);
    else
        value = amplitude*c(2)/scale;
    end
    logRatio = logDet + logScale - logDelta;
    if logRatio < 0
        % Original conditional determinant ridge, with zero at rank loss.
        ratio = exp(logRatio);
        value = value*(ratio/(1+ratio));
    end
    f(j) = value;
end
end

function [c,logDet] = weightedFit(z,y,rootWeight,degree)
% Pivoted QR avoids forming normal equations or expanding determinants.
p = degree+1;
A = zeros(numel(z),p);
A(:,1) = rootWeight;
for j = 2:p
    A(:,j) = A(:,j-1).*z;
end
c = zeros(p,1);
logDet = -Inf;
% A rank-deficient pilot can still estimate the lower powers.
for k = p:-1:1
    [Q,R,order] = qr(A,0);
    d = abs(diag(R));
    if min(d) > numel(z)*eps(max(d))
        c(order) = R\(Q.'*(rootWeight.*y));
        if degree >= 3
            % Do not infer a bandwidth from a roundoff-sized derivative.
            c(abs(c) <= 32*eps(max(d))/min(d)) = 0;
        end
        if k == p && nargout > 1
            logDet = 2*sum(log(d));
        end
        return
    end
    A(:,k) = [];
end
end
