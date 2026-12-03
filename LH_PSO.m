function [Best_score,Best_pos,Convergence_curve]=LHPSO(SearchAgents_no,Max_iter,lb,ub,dim,fobj,tasks,vm_mips)
    if isscalar(lb)
        lb=lb*ones(1,dim);
        ub=ub*ones(1,dim);
    end

    vel=zeros(SearchAgents_no,dim);
    X=initialization(SearchAgents_no,dim,ub,lb);
    Convergence_curve=zeros(1,Max_iter);

    pBest=X;
    pBestScore=zeros(SearchAgents_no,1);
    for i=1:SearchAgents_no
        pBestScore(i)=fobj(X(i,:),tasks,vm_mips);
    end

    [gBestScore,gBestIndex]=min(pBestScore);
    gBest=pBest(gBestIndex,:);

    w_max=0.9; w_min=0.4; c1=2; c2=2;

    for iter=1:Max_iter
        w=w_max-((w_max-w_min)*iter/Max_iter);

        for i=1:SearchAgents_no
            r1=rand; r2=rand;
            vel(i,:)=w*vel(i,:)+c1*r1*(pBest(i,:)-X(i,:))+c2*r2*(gBest-X(i,:));
            X(i,:)=X(i,:)+vel(i,:);

            Flag4ub=X(i,:)>ub; Flag4lb=X(i,:)<lb;
            X(i,:)=(X(i,:).*(~(Flag4ub+Flag4lb)))+ub.*Flag4ub+lb.*Flag4lb;

            fitness=fobj(X(i,:),tasks,vm_mips);

            if fitness<pBestScore(i)
                pBestScore(i)=fitness;
                pBest(i,:)=X(i,:);
            end
        end

        [currentBestScore,index]=min(pBestScore);
        if currentBestScore<gBestScore
            gBestScore=currentBestScore;
            gBest=pBest(index,:);
        end

        Convergence_curve(iter)=gBestScore;
    end

    Best_score=gBestScore;
    Best_pos=gBest;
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