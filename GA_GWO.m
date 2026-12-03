function [Best_score,Best_pos,Convergence_curve]=GA_GWO(SearchAgents_no,Max_iter,lb,ub,dim,fobj,tasks,vm_powers)
    if isscalar(lb)
        lb=lb*ones(1,dim);
        ub=ub*ones(1,dim);
    end

    X=initialization(SearchAgents_no,dim,ub,lb);
    Convergence_curve=zeros(1,Max_iter);
    fitness=zeros(SearchAgents_no,1);

    for i=1:SearchAgents_no
        fitness(i)=fobj(X(i,:),tasks,vm_powers);
    end

    [sortedFit,sortedIndex]=sort(fitness);
    alphaScore=sortedFit(1); alphaPos=X(sortedIndex(1),:);
    betaScore=sortedFit(2);  betaPos=X(sortedIndex(2),:);
    deltaScore=sortedFit(3); deltaPos=X(sortedIndex(3),:);

    for iter=1:Max_iter
        a=2-iter*(2/Max_iter);

        for i=1:SearchAgents_no
            for j=1:dim
                r1=rand; r2=rand;
                A1=2*a*r1-a; C1=2*r2;
                D_alpha=abs(C1*alphaPos(j)-X(i,j));
                X1=alphaPos(j)-A1*D_alpha;

                r1=rand; r2=rand;
                A2=2*a*r1-a; C2=2*r2;
                D_beta=abs(C2*betaPos(j)-X(i,j));
                X2=betaPos(j)-A2*D_beta;

                r1=rand; r2=rand;
                A3=2*a*r1-a; C3=2*r2;
                D_delta=abs(C3*deltaPos(j)-X(i,j));
                X3=deltaPos(j)-A3*D_delta;

                X(i,j)=(X1+X2+X3)/3;
            end

            Flag4ub=X(i,:)>ub; Flag4lb=X(i,:)<lb;
            X(i,:)=(X(i,:).*(~(Flag4ub+Flag4lb)))+ub.*Flag4ub+lb.*Flag4lb;

            fitness(i)=fobj(X(i,:),tasks,vm_powers);
        end

        [sortedFit,sortedIndex]=sort(fitness);
        newAlpha=sortedFit(1); newAlphaPos=X(sortedIndex(1),:);
        newBeta=sortedFit(2);  newBetaPos=X(sortedIndex(2),:);
        newDelta=sortedFit(3); newDeltaPos=X(sortedIndex(3),:);

        if newAlpha<alphaScore
            alphaScore=newAlpha; alphaPos=newAlphaPos;
        end
        if newBeta<betaScore
            betaScore=newBeta; betaPos=newBetaPos;
        end
        if newDelta<deltaScore
            deltaScore=newDelta; deltaPos=newDeltaPos;
        end

        % GA 交叉变异（已删除 round）
        for i=1:SearchAgents_no/2
            a=randi(SearchAgents_no);
            b=randi(SearchAgents_no);
            parent1=X(a,:); parent2=X(b,:);
            crossPoint=randi(dim-1);
            child1=[parent1(1:crossPoint),parent2(crossPoint+1:end)];
            child2=[parent2(1:crossPoint),parent1(crossPoint+1:end)];

            fitChild1=fobj(child1,tasks,vm_powers);
            fitChild2=fobj(child2,tasks,vm_powers);

            if fitChild1<fitness(a)
                X(a,:)=child1; fitness(a)=fitChild1;
            end
            if fitChild2<fitness(b)
                X(b,:)=child2; fitness(b)=fitChild2;
            end
        end

        mutationRate=0.1;
        for i=1:SearchAgents_no
            if rand<mutationRate
                pos=randi(dim);
                X(i,pos)=lb(pos)+rand*(ub(pos)-lb(pos));
                fitness(i)=fobj(X(i,:),tasks,vm_powers);
            end
        end

        Convergence_curve(iter)=alphaScore;
    end

    Best_score=alphaScore;
    Best_pos=alphaPos;
end

function X=initialization(N,dim,ub,lb)
    if length(lb)==1
        X=rand(N,dim).*(ub-lb)+lb;
    else
        for i=1:dim
            X(:,i)=rand(N,1).*(ub(i)-lb(i))+lb(i);
        end
    end
end